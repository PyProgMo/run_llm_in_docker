#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container (paths are /workspace/...).
# Downloads the vision tower (mmproj) of Qwen4-35B-A3B, so the model can read
# images (Cline screenshots, .png/.jpg). Without it llama-server rejects every
# image ("image input is not supported").
#
# ggml-org's Q8_0 file (614 MB), not Unsloth's F16 one (899 MB): same encoder
# (27-layer ViT, qwen3vl_merger projector, identical metadata, checked against
# unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf), and the 285 MB it saves matter
# on a card the 256K setup fills almost completely.
# Saved next to the model: /workspace/models/Qwen4-35B-A3B-GGUF/
set -euo pipefail

pip install -q -U huggingface_hub hf_transfer

python3 /workspace/scripts/download_models/download_model.py \
  --repo ggml-org/Qwen4-35B-A3B-GGUF \
  --file mmproj-Qwen4-35B-A3B-Q8_0.gguf \
  --name Qwen4-35B-A3B-GGUF
