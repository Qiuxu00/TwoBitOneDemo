"""Packed W2/A4 deployment; optional Triton is imported only when installed."""
def install(*args, **kwargs):
    from .optimize import install as implementation
    return implementation(*args, **kwargs)

def configure_deterministic_runtime():
    """Require deterministic CUDA reductions and cuBLAS before model loading.

    cudnn.deterministic alone does not cover the quantizer's scatter_add_
    gradient accumulation. Unsupported nondeterministic operations must fail,
    never silently downgrade the exact checkpoint-continuation requirement.
    """
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # PyTorch 2.2 flash SDPA backward can still use atomic q-gradient
    # accumulation despite the global deterministic flag. Keep the author's
    # unchanged noncausal SDPA call, but force its mathematical backend.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
