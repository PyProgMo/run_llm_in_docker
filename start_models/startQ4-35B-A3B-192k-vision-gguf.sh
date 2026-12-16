#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container. Qwen4-35B-A3B, Unsloth UD-Q4_K_M,
# with images: startQ4-35B-A3B-256k-gguf.sh plus the vision tower, so Cline can
# send .png/.jpg/.gif/.bmp/.webp screenshots. Window 192K (196608 tokens).
# Not run on this box yet: every number is an estimate. The memory plan, the RAM
# switches (--cache-ram 0, -ctxcp 8), prefill speed and tuning are explained in
# startQ4-35B-A3B-256k-gguf.sh; this file differs only where noted here.
#
# Needs: download_models/download_qwen4-35b-a3b-mmproj.sh
#   mmproj-Qwen4-35B-A3B-Q8_0.gguf (614 MB): 27-layer vision encoder, 8-bit.
#   The language model is the same UD-Q4_K_M file as in the text-only script.
#
# Why 192K instead of 256K: the vision tower takes ~0.57 GiB of VRAM for its
# weights and ~0.4 GiB (estimate) for encoding an image. The 64K tokens less of
# q8_0 KV cache free ~0.9 GiB. -ncmoe stays 27, so RAM stays ~14.7 GiB.
#   card: weights 9.33 + KV 2.74 + state 0.07 + compute ~2.0 + vision ~0.97 = ~15.1 of 15.38
#
# --image-max-tokens 1024: one image takes at most 1024 tokens of the window
# (one token per 32x32 px, so ~1024x1024 px; larger screenshots are scaled
# down). Raise it for fine print, at the cost of context and VRAM.
#
# If the card runs out of memory at load: raise -ncmoe to 28 (+0.47 GiB RAM).
#
# For the 192K script, I recommend these settings in Cline (OpenAI Compatible provider, under Model Configuration):
#
# Setting	Value
# Context Window Size	190000
# Max Output Tokens	16384
# Supports Images	on
# Temperature	1.0

export ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:$LD_LIBRARY_PATH"

/workspace/llama.cpp-qwen4/build/bin/llama-server \
  -m /workspace/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --device ROCm0 \
  --gpu-layers all \
  -ncmoe 27 \
  --load-mode none \
  --lazy-mode on \
  --threads 8 \
  -c 196608 \
  -np 1 \
  --fit off \
  -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 \
  -ctxcp 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --mmproj /workspace/models/Qwen4-35B-A3B-GGUF/mmproj-Qwen4-35B-A3B-Q8_0.gguf \
  --image-max-tokens 1024 \
  --jinja \
  --host 0.0.0.0 --port 41223
