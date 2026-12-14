#!/usr/bin/env bash
# #ai-assisted with Claude (Anthropic) with human supervision
# Pin the validated software set: constraints file, extension arch list, Dockerfile.
# Run inside the validated venv: bash pin_validated_set.sh
set -euo pipefail

# 1. Generate constraints from the environment that passed validation.
pip freeze | grep -E '^(torch|triton|nvidia-nccl|nvidia-cudnn|nvidia-cublas)' \
  | tee constraints.txt

# 2. Reinstall elsewhere with exact versions; pip refuses anything else.
#    pip install -c constraints.txt torch

# 3. Build extensions only for the GPU generations you run (A100=8.0, H100=9.0).
export TORCH_CUDA_ARCH_LIST="8.0;9.0"

# 4. Dockerfile snippet (digest placeholder: resolve with `docker buildx imagetools inspect`).
cat > Dockerfile.snippet <<'DOCKER'
FROM nvcr.io/nvidia/pytorch@sha256:<DIGEST_PLACEHOLDER>
COPY constraints.txt /tmp/constraints.txt
RUN pip install -c /tmp/constraints.txt -r requirements.txt
# Build-time assertion: fail the build if the stack drifts from the validated set.
RUN python -c "import torch; assert torch.__version__.startswith('2.14.1'); \
assert torch.version.cuda == '13.0'; print(torch.__version__, torch.version.cuda)"
DOCKER
