#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container. Qwen4-35B-A3B, Unsloth UD-Q4_K_M
# (download_models/download_qwen4-35b-a3b.sh). llama.cpp architecture: qwen4exp.
# Not run on this box yet: every memory number below is an estimate.
#
# Layout: 41 blocks (40 + the MTP block). 30 are Gated DeltaNet (recurrent),
# 10 are Qwen Sparse Attention with only 2 KV heads (head dim 256), so the KV
# cache is small: ~25KB/token (third-party measurement), ~1.6GB at -c 65536.
#
# Memory plan (GiB), 16GB VRAM + up to 16GB RAM:
#   main file 22.04 = ~19.3 of expert tensors (~0.47 per block) + ~2.7 the rest
#   -ncmoe 22 keeps the experts of blocks 0-21 in RAM:     ~10.4 RAM
#   on the card: 22.04 - 10.4 + KV 1.6 + compute ~1.5 ≈ 14.8 of 15.4 usable
#   RAM total: ~10.4 experts + ~1.5 host buffers/token_embd
#              + <=1 prompt cache + ~0.55 checkpoints ≈ 13.5 (< 16)
# The 10.73 GiB n-gram table (second file) is NOT in RAM: --lazy-mode on reads
# its rows from disk on demand (needs mmap; the loader maps that file even with
# --load-mode none). It only shows up as page cache, which the kernel can drop.
# Look for "per_layer_token_embd.weight ... lazy read enabled" in the log.
#
# Tune -ncmoe after each restart: run `rocm-smi --showmeminfo vram` in the
# container. Free VRAM left -> lower N (more experts on the GPU, faster).
# Fails to load / OOM -> raise N. Each step moves ~0.47 GiB between card and
# RAM. A larger -c needs a larger N: +1 per ~20K tokens of context.
# Check: python3 start_models/serve.py plan qwen4-35b-a3b --ctx 65536 --cpu-moe 22
#
# RAM: --cache-ram 1024 caps the prompt cache (old conversations kept in RAM)
# at 1 GiB, down from the default 8 GiB that would break the 16GB budget.
# -ctxcp 8 keeps 8 context checkpoints (default 32), ~65 MiB of recurrent state
# each. For 256K context see startQ4-35B-A3B-256k-gguf.sh.
#
# --load-mode none: as in startQ3.6-35B-A3B-gguf.sh, the experts kept in RAM
# need a real copy anyway with -ncmoe; mmap only adds page-fault overhead.
#
# MTP (--spec-type draft-mtp) is left off: with half of the experts on the CPU,
# verifying drafted tokens touches more experts in RAM per step, so the gain is
# unclear. Worth a try later, like startBonsai2.5-27B-mtp-gguf.sh.
#
# Sampling: the model card's thinking-mode defaults. Thinking is on (reasoning
# effort "high"). Per request, send
#   "chat_template_kwargs": {"reasoning_effort": "low"}   (or "off", "xhigh")
# For non-thinking use the card says: --temp 0.7 --top-p 0.8 --presence-penalty 1.5
# llama.cpp: the newer build in /workspace/llama.cpp-qwen4 (build_llama_qwen4.sh).
# The main /workspace/llama.cpp (Nov 11) fails on this GGUF with
# "unknown pre-tokenizer type: 'qwen4'".
#
# Images (VISION=1, the default): loads the vision tower (mmproj-Qwen4-35B-A3B-Q8_0.gguf,
# download_models/download_qwen4-35b-a3b-mmproj.sh), so Cline can send .png/.jpg
# screenshots. ~0.57 GiB weights + ~0.4 GiB compute on the card, made room for
# with 2 more blocks of experts in RAM (-ncmoe 24): RAM ~14.2 GiB.
# Text only: VISION=0 ./startQ4-35B-A3B-gguf.sh (-ncmoe 22, RAM ~13.3 GiB)
export ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:$LD_LIBRARY_PATH"

if [ "${VISION:-1}" = "1" ]; then
  NCMOE=24
  VISION_ARGS=(--mmproj /workspace/models/Qwen4-35B-A3B-GGUF/mmproj-Qwen4-35B-A3B-Q8_0.gguf --image-max-tokens 1024)
else
  NCMOE=22
  VISION_ARGS=()
fi

/workspace/llama.cpp-qwen4/build/bin/llama-server \
  -m /workspace/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --device ROCm0 \
  --gpu-layers all \
  -ncmoe "$NCMOE" \
  --load-mode none \
  --lazy-mode on \
  --threads 8 \
  -c 65536 \
  -np 1 \
  --fit off \
  --cache-type-k f16 --cache-type-v f16 \
  --cache-ram 1024 \
  -ctxcp 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  "${VISION_ARGS[@]}" \
  --jinja \
  --host 0.0.0.0 --port 41223
