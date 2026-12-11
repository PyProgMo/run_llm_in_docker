#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container (paths are /workspace/...).
# Downloads Qwen4-35B-A3B (MoE: 256 experts, 8 + 1 shared active, ~3B active
# params/token, 1M context) as Unsloth's UD-Q4_K_M quant from
# unsloth/Qwen4-35B-A3B-GGUF into /workspace/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/
#
# Two files, 32.77 GiB (35.2 GB) in all:
#   -00001-of-00002.gguf  22.04 GiB  the model itself, MTP head included (blk.40)
#   -00002-of-00002.gguf  10.73 GiB  only per_layer_token_embd: Qwen 4's 20B-param
#                                    n-gram embedding table (IQ4_NL, 160M rows x 128)
# The second file never goes to the GPU, and llama.cpp does not load it into RAM
# either: it is read from disk a few rows per token (--lazy-mode, see
# start_models/startQ4-35B-A3B-gguf.sh). So the 16GB VRAM + 16GB RAM budget only
# has to hold the first file plus the KV cache.
#
# Why Qwen4-35B-A3B: it is the only open-weights Qwen 4 so far (released
# 2026-12-04; Qwen4-Max is API-only, and there is no official dense 27B yet).
# Why UD-Q4_K_M: the largest quant that keeps ~4GB of the 16GB RAM budget free
# at 64K context. Larger, same table file: UD-Q4_K_XL (23.02 GiB). Smaller:
# UD-IQ4_XS (19.11 GiB), UD-Q3_K_XL (18.03 GiB). Q5 and up ship a larger
# (14.31 GiB) table file. To switch, change both UD-Q4_K_M below and the -m path
# in the start script.
#
# Not downloaded: the vision tower (mmproj-*.gguf), text-only serving like the
# other models here. The repo's MTP/ folder is not needed: the main file already
# carries the MTP layer.
set -euo pipefail

pip install -q -U huggingface_hub hf_transfer

python3 /workspace/scripts/download_models/download_model.py \
  --repo unsloth/Qwen4-35B-A3B-GGUF \
  --pattern "UD-Q4_K_M/*.gguf"
