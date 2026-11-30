#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container (paths are /workspace/...).
# Downloads Ternary Bonsai 2.5 27B (PrismML, ternary weights, agentic
# tuning on the Qwen3.8-27B hybrid-attention architecture) from
# prism-ml/Ternary-Bonsai-2.5-27B-GGUF into /workspace/models/Ternary-Bonsai-2.5-27B-GGUF
#
# Picks the Q2_0 file (7.67GB): the only packing that runs on stock llama.cpp.
# The repo's PTQ1_0 (5.99GB) and PQ2_0 (7.25GB) files need PrismML's own
# llama.cpp fork, and stock builds reject them as unknown types. Q2_0 needs
# llama.cpp b11556 or newer; this box's build (956591f45) is well past that.
# The MTP variant is a separate script: download_bonsai2.5-27b-mtp.sh.
# The vision tower (mmproj) is not downloaded -- text-only serving.
set -euo pipefail

pip install -q -U huggingface_hub hf_transfer

python3 /workspace/scripts/download_models/download_model.py \
  --repo prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
  --file Ternary-Bonsai-2.5-27B-Q2_0.gguf
