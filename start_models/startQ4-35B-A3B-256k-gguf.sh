#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container. Qwen4-35B-A3B, Unsloth UD-Q4_K_M,
# long-context variant of startQ4-35B-A3B-gguf.sh: a 256K window (262144 tokens)
# for agentic work, the card filled almost completely, ~14.7 GiB of RAM.
# Not run on this box yet: every number is an estimate. Start
# startQ4-35B-A3B-gguf.sh (64K) once first to check the model loads at all.
#
# What makes 256K fit: the q8_0 KV cache. Only 10 of the 41 blocks keep keys and
# values (2 KV heads x 256) plus the 11 sparse-attention indexer caches: ~25 KiB
# per token at f16, ~14.6 KiB at q8_0 (assuming the indexer keys stay f16).
#   f16  at 256K: 6.3 GiB of KV -> ~31 blocks of experts must go to RAM -> RAM over 16 GB
#   q8_0 at 256K: 3.7 GiB of KV -> 27 blocks of experts in RAM          -> ~14.7 GiB RAM
# A quantized V cache needs flash attention (-fa on). Untested on qwen4exp on
# gfx906. If the load fails or the output is garbage, use the f16 fallback
# below instead.
#
# Memory plan (GiB). Main file 22.02 = 19.28 experts (0.470 per block, 41 blocks)
# + 2.74 the rest, read from the UD-Q4_K_M header:
#   card (15.38 usable): weights 22.02 - 27 x 0.470 = 9.33
#                        + KV 3.65 + recurrent state 0.07 + compute ~2.0 = ~15.05
#   RAM: experts 12.69 + host buffers/token_embd ~1.5 + 8 checkpoints ~0.55 = ~14.7
#   disk: the 10.73 GiB n-gram table, read on demand (--lazy-mode on)
# The compute buffer is the least certain number: the server prints
# "compute buffer size" for ROCm0 at load. Compare it with the 2.0 above.
#
# RAM switches that the defaults would blow up:
#   --cache-ram 0   the default keeps up to 8 GiB of old prompts in RAM to swap
#                   conversations in and out. With one slot, the slot's own KV
#                   (on the card) still keeps the running conversation, so an
#                   agent that appends turns reuses its prefix without it.
#                   Cost: switching to a *different* long conversation re-reads
#                   it from scratch.
#   -ctxcp 8        context checkpoints (default 32): copies of the recurrent
#                   state (~65 MiB each) the server rolls back to when a new
#                   prompt diverges from the cached one. The 30 DeltaNet blocks
#                   cannot be rewound otherwise, so 0 would mean a full re-read
#                   of the whole prompt whenever the agent edits its history.
#
# Prefill (reading the prompt): with 27 blocks of experts in RAM, llama.cpp
# copies them to the card over PCIe for each batch of >= 32 tokens (op offload,
# on by default). ~12.7 GiB per batch over PCIe 3.0 is ~1 s, so with -ub 512 the
# upper bound is ~500 tokens/s: a fresh 200K-token prompt takes ~7 min. Later
# turns only read the new tokens. Larger -ub (1024/2048) reads prompts faster
# but grows the compute buffer: raise -ncmoe by 1-2 when you try it.
#
# Tuning after the first load (rocm-smi --showmeminfo vram):
#   free VRAM > 1 GiB  -> lower -ncmoe by 1 per ~0.47 GiB (faster generation)
#   load fails / OOM   -> raise -ncmoe by 1 (each moves 0.47 GiB to RAM)
#   RAM too high       -> lower -c: each block of experts back on the card
#                         costs ~33K tokens of q8_0 window
# f16 fallback (no quantized KV): -c 163840 -ncmoe 28 --cache-type-k f16
#   --cache-type-v f16 (drop -fa on): ~15.2 GiB RAM, card ~14.8 GiB.
# Check: python3 start_models/serve.py plan qwen4-35b-a3b-256k --ctx 262144 --cpu-moe 27
# llama.cpp: the newer build in /workspace/llama.cpp-qwen4 (build_llama_qwen4.sh).
# The main /workspace/llama.cpp (Nov 11) fails on this GGUF with
# "unknown pre-tokenizer type: 'qwen4'".
#
# Images (VISION=1, the default): loads the vision tower (mmproj-Qwen4-35B-A3B-Q8_0.gguf,
# download_models/download_qwen4-35b-a3b-mmproj.sh), so Cline can send .png/.jpg
# screenshots. Costs ~0.57 GiB of VRAM + ~0.4 GiB vision compute, paid for by a
# smaller window: 192K (196608) instead of 256K. RAM stays ~14.7 GiB.
# --image-max-tokens 1024 caps one image at 1024 tokens (32x32 px per token, so
# ~1024x1024 px; larger screenshots are scaled down). Raise it for fine print,
# at the cost of context and compute buffer.
# Text only, full 256K window:  VISION=0 ./startQ4-35B-A3B-256k-gguf.sh
export ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:$LD_LIBRARY_PATH"

if [ "${VISION:-1}" = "1" ]; then
  CTX=196608
  VISION_ARGS=(--mmproj /workspace/models/Qwen4-35B-A3B-GGUF/mmproj-Qwen4-35B-A3B-Q8_0.gguf --image-max-tokens 1024)
else
  CTX=262144
  VISION_ARGS=()
fi

/workspace/llama.cpp-qwen4/build/bin/llama-server \
  -m /workspace/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --device ROCm0 \
  --gpu-layers all \
  -ncmoe 27 \
  --load-mode none \
  --lazy-mode on \
  --threads 8 \
  -c "$CTX" \
  -np 1 \
  --fit off \
  -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 0 \
  -ctxcp 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  "${VISION_ARGS[@]}" \
  --jinja \
  --host 0.0.0.0 --port 41223
