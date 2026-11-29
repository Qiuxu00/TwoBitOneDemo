"""Phase-specific CUDA memory measurements without changing model computations.

This tracker OWNS the device's native PyTorch peak counters while in use.
Each non-nested scope synchronizes, saves the preceding high-water marks, and
resets native peaks. Scope peaks are absolute bytes (including resident model
and optimizer state), not allocation deltas. Overall maxima are retained in
Python, including peaks observed before the first scope and between scopes.

IMPORTANT: remove legacy reset_peak_memory_stats() calls and replace legacy
max_memory_*() reads. Native peaks now refer to the current/last scope, not an
entire training run. A virtual mark preserves an old measurement interval:

    memory = MemoryTracker(output, torch_module=torch, metadata={'stage': 'lora'})
    with memory.scope('model_setup'):
        ...
    with memory.scope('teacher_targets', split='train'):
        ...
    block_mark = memory.mark()       # instead of the old native reset
    with memory.scope('development', block=1, epoch=0):
        ...
    with memory.scope('train_update', block=1, epoch=1, update=1, batch_size=4):
        ...                         # forward, backward, clip, optimizer.step
    with memory.scope('export', block=1):
        ...
    old_report_fields = memory.peaks(since=block_mark)
    training_only = memory.peaks(scopes=('train_update',), since=block_mark)
    memory.close()

All GPU work in an interval must be inside named scopes for peaks(since=...)
to cover that interval. Overall peaks additionally cover unscoped gaps, but
gaps cannot be retrospectively attributed to a training phase. No parameters,
gradients, random states, allocator cache, or model modes are changed here.
Reserved memory is the PyTorch allocator's reservation, not total device or
process memory reported by nvidia-smi. A separate device sampler is needed
for those measurements.
"""
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import time


class MemoryTracker:
    """Record scoped memory peaks to memory.jsonl and memory_summary.json.

    Scopes must be sequential and owned by one thread. Do not nest scopes or
    use another peak-resetting tracker on the same CUDA device concurrently.
    Epoch/update/block and other scalar identifiers are arbitrary context
    keywords; every row also contains the tracker-wide metadata.
    """

    def __init__(self, output, *, torch_module=None, device=None, metadata=None,
                 log_name='memory.jsonl', summary_name='memory_summary.json',
                 summary_every=20):
        self.torch = torch_module or importlib.import_module('torch')
        self.cuda = self.torch.cuda
        self.device = self.cuda.current_device() if device is None else device
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / log_name
        self.summary_path = self.output / summary_name
        self.metadata = dict(metadata or {})
        json.dumps(self.metadata, allow_nan=False)
        self.started_unix = time.time()
        self.session_id = f'{time.time_ns()}'
        self.summary_every = max(1, int(summary_every))
        self._active = None
        self._closed = False
        self._sequence = 0
        self._scope_count = 0
        self._segments = []
        self._by_scope = {}
        self._overall = dict(peak_allocated_bytes=0, peak_reserved_bytes=0)
        self._last_sample = None
        # Preserve prior peaks before the first native reset. This includes
        # already completed setup in the same process, but cannot label it.
        sample = self._sample()
        self._write('tracker_start', sample, includes_preexisting_native_peaks=True)
        self.write_summary()

    def _sample(self, *, synchronize=True):
        if synchronize:
            self.cuda.synchronize(self.device)
        result = dict(
            allocated_bytes=int(self.cuda.memory_allocated(self.device)),
            reserved_bytes=int(self.cuda.memory_reserved(self.device)),
            peak_allocated_bytes=int(self.cuda.max_memory_allocated(self.device)),
            peak_reserved_bytes=int(self.cuda.max_memory_reserved(self.device)))
        for key in self._overall:
            self._overall[key] = max(self._overall[key], result[key])
        self._last_sample = result
        return result

    def _write(self, event, sample, **extra):
        self._sequence += 1
        row = dict(format='scoped_cuda_memory_v1', session_id=self.session_id,
                   sequence=self._sequence, event=event, time_unix=time.time(),
                   device=str(self.device), metadata=self.metadata, **sample,
                   overall_peak_allocated_bytes=self._overall['peak_allocated_bytes'],
                   overall_peak_reserved_bytes=self._overall['peak_reserved_bytes'],
                   **extra)
        with self.log_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        return row

    def mark(self):
        """Start a virtual reporting interval; does not reset any CUDA counter."""
        if self._active is not None:
            raise RuntimeError('Place a memory mark between scopes')
        return len(self._segments)

    def begin_scope(self, name, **context):
        """Begin one phase; returns a token that must be passed to end_scope."""
        if self._closed:
            raise RuntimeError('Memory tracker is closed')
        if self._active is not None:
            raise RuntimeError('Memory scopes cannot overlap or nest')
        if not isinstance(name, str) or not name:
            raise ValueError('A nonempty phase name is required')
        json.dumps(context, allow_nan=False)
        self._sample()  # preserve the preceding native peak before resetting
        self.cuda.reset_peak_memory_stats(self.device)
        sample = self._sample(synchronize=False)
        self._scope_count += 1
        token = self._scope_count
        self._active = dict(token=token, scope=name, context=dict(context),
                            begin=time.perf_counter(), begin_allocated_bytes=sample['allocated_bytes'],
                            begin_reserved_bytes=sample['reserved_bytes'])
        self._write('scope_begin', sample, scope=name, scope_id=token,
                    context=context, native_peaks_reset=True)
        return token

    def end_scope(self, token, *, error_type=None):
        """Finish a phase, preserving its peaks even when its computation failed."""
        active = self._active
        if active is None or active['token'] != token:
            raise RuntimeError('Memory scope token does not match the active scope')
        sampling_error = None
        try:
            sample = self._sample()
        except Exception as exc:
            if error_type is None:
                self._active = None
                raise
            # An original CUDA failure must not be hidden by measurement.
            sampling_error = type(exc).__name__
            try:
                sample = self._sample(synchronize=False)
            except Exception:
                sample = dict(self._last_sample)
        self._active = None
        seconds = time.perf_counter() - active['begin']
        segment = dict(scope=active['scope'], scope_id=token,
                       peak_allocated_bytes=sample['peak_allocated_bytes'],
                       peak_reserved_bytes=sample['peak_reserved_bytes'],
                       failed=error_type is not None, sampling_error=sampling_error)
        self._segments.append(segment)
        stats = self._by_scope.setdefault(active['scope'], dict(
            completed_scopes=0, failed_scopes=0, sampling_error_scopes=0,
            peak_allocated_bytes=0, peak_reserved_bytes=0, seconds=0.))
        stats['completed_scopes'] += int(error_type is None)
        stats['failed_scopes'] += int(error_type is not None)
        stats['sampling_error_scopes'] += int(sampling_error is not None)
        stats['seconds'] += seconds
        for key in self._overall:
            stats[key] = max(stats[key], sample[key])
        row = self._write('scope_end', sample, scope=active['scope'], scope_id=token,
                          context=active['context'], seconds=seconds,
                          begin_allocated_bytes=active['begin_allocated_bytes'],
                          begin_reserved_bytes=active['begin_reserved_bytes'],
                          error_type=error_type, sampling_error=sampling_error)
        if error_type or active['scope'] != 'train_update' or token % self.summary_every == 0:
            self.write_summary()
        return row

    @contextmanager
    def scope(self, name, **context):
        token = self.begin_scope(name, **context)
        try:
            yield self
        except BaseException as exc:
            try:
                self.end_scope(token, error_type=type(exc).__name__)
            except Exception as logging_exc:
                self._active = None
                # Preserve the training exception; expose diagnostic failure
                # without attempting further CUDA operations.
                try:
                    self._write('tracking_error', self._last_sample or {},
                                scope=name, scope_id=token, context=context,
                                error_type=type(exc).__name__,
                                tracking_error_type=type(logging_exc).__name__)
                except Exception:
                    pass
            raise
        else:
            self.end_scope(token)

    def peaks(self, scopes=None, *, since=0, include_failed=True):
        """Maxima of finished scopes in a virtual interval, in integer bytes.

        This is the replacement for legacy accumulated peak readers. Use
        scopes=('train_update',) for training-only peaks. Failed scopes are
        retained by default so an out-of-memory attempt is not concealed.
        Read after exiting scope(), never inside it. No CUDA call is made.
        """
        if not isinstance(since, int) or not 0 <= since <= len(self._segments):
            raise ValueError('Invalid virtual memory interval')
        if isinstance(scopes, str):
            scopes = (scopes,)
        allowed = None if scopes is None else set(scopes)
        selected = [s for s in self._segments[since:]
                    if (allowed is None or s['scope'] in allowed)
                    and (include_failed or not s['failed'])]
        return {key: max((s[key] for s in selected), default=0) for key in self._overall}

    def cumulative_peaks(self):
        """Whole observed process interval, including unscoped/preexisting peaks."""
        return dict(self._overall)

    def snapshot(self, event='sample', **context):
        """Synchronize and record current memory; does not clear peak counters."""
        if self._closed:
            raise RuntimeError('Memory tracker is closed')
        sample = self._sample()
        active = self._active
        return self._write(event, sample,
                           scope=active['scope'] if active else None,
                           scope_id=active['token'] if active else None,
                           context=context)

    def write_summary(self):
        result = dict(format='scoped_cuda_memory_v1', session_id=self.session_id,
                      started_unix=self.started_unix, updated_unix=time.time(),
                      closed=self._closed, device=str(self.device), metadata=self.metadata,
                      unit='bytes', peak_semantics='absolute_allocated_and_allocator_reserved',
                      summary_coverage='current_tracker_session; preceding_sessions_remain_in_jsonl',
                      native_peaks_reset_at='each_scope_begin_after_synchronization',
                      cumulative_includes_preexisting_and_unscoped_peaks=True,
                      includes_device_driver_and_other_process_memory=False,
                      overall=self.cumulative_peaks(), by_scope=self._by_scope,
                      ended_scopes=len(self._segments),
                      active_scope=(self._active['scope'] if self._active else None))
        temporary = self.summary_path.with_name(self.summary_path.name + '.tmp')
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                         allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(self.summary_path)
        return result

    def close(self):
        if self._active is not None:
            raise RuntimeError('Finish the active memory scope before closing')
        if not self._closed:
            self._write('tracker_end', self._sample())
            self._closed = True
            self.write_summary()
