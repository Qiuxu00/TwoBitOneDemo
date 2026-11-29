# Installation

## Reproduction environment

The recorded OpenVLA-OFT experiments used an NVIDIA RTX 3090 with PyTorch 2.2.0 and CUDA 12.1. Use Linux and Python 3.10 for training and LIBERO. The lightweight artifact-management tools run on Windows, Linux, and macOS without a GPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.0 torchvision==0.17.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e ".[oft,dev]"
python -m pip install triton==2.2.0
```

For a newer PyTorch/CUDA stack, install matching PyTorch, torchvision, and Triton releases before the editable install. Record those versions when reporting results. The CUDA tests check the custom kernels against the reference implementation on the local device. The original full workflow targets Python 3.10; Python 3.12 uses TensorFlow 2.16.1 for preprocessing.

## Upstream policy and simulator

The model adapter uses the original OpenVLA-OFT policy, processor, action head, and proprioceptive projector. Install the official source alongside this repository:

```bash
git clone https://github.com/moojink/openvla-oft.git third_party/openvla-oft
git -C third_party/openvla-oft checkout e4287e94541f459edc4feabc4e181f537cd569a8
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e third_party/LIBERO
python -m pip install -e ".[evaluation]"
```

The exported model is based on `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` at revision `638918f3d1c2e43a39a8a20772bdb8b91835e4b7`. Keep this model identity fixed for the provided checkpoints. Model auxiliary-file hashes are recorded in the artifact manifests.

The adapter imports the pinned OFT checkout directly. TensorFlow 2.15 supplies the original image preprocessing and uses the CPU; PyTorch runs the policy on the GPU. Headless LIBERO evaluation generally uses `MUJOCO_GL=egl`; choose the renderer supported by your machine.

## Verify the install

```bash
python -c "import w2a4_vla; print(w2a4_vla.__file__)"
python scripts/verify_checkpoint.py --help
python scripts/train.py --help
python scripts/evaluate.py --help
python -m pytest tests -m "not cuda and not integration"
```

These tests do not require a full checkpoint. A complete policy prediction additionally requires the verified model bundle and upstream OFT dependencies; a simulator rollout also requires LIBERO and its task assets.
