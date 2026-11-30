#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container (paths are /workspace/...).
# Downloads the MTP variant of Ternary Bonsai 2.5 27B (Q2_0-mtp, 7.91GB) from
# prism-ml/Ternary-Bonsai-2.5-27B-GGUF into /workspace/models/Ternary-Bonsai-2.5-27B-GGUF
#
# Same model as download_bonsai2.5-27b.sh plus a multi-token prediction head,
# used for speculative decoding by start_models/startBonsai2.5-27B-mtp-gguf.sh.
# It is a full model file, not a separate draft, so it is loaded as -m
# (in place of the base file) when MTP is on. Both files can sit side by side.
set -euo pipefail

pip install -q -U huggingface_hub hf_transfer

python3 /workspace/scripts/download_models/download_model.py \
  --repo prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
  --file Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf
