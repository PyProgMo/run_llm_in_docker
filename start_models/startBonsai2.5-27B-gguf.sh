#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container.
# Ternary Bonsai 2.5 27B, Q2_0 file (7.67GB). Whole model on the MI50, dense,
# so no --cpu-moe/-ncmoe.
#
# Context math: 16GB VRAM - 7.67GB weights leaves ~8GB. The model is the same
# hybrid Gated-DeltaNet layout as Qwen3.8-27B (only 16 of 64 layers grow a
# KV cache), so at q8_0 that's ~32KiB/token: -c 65536 costs ~2GB of cache,
# leaving room for compute buffers. The model's full 262K context would need
# ~8GB of cache and won't fit alongside the weights. Raise -c if
# `rocm-smi --showmeminfo vram` shows plenty of headroom after load.
#
# Sampling follows the model card's thinking-mode recommendation, with
# --min-p 0 because llama.cpp defaults to 0.05. -np 1 limits the server to a
# single slot: the card notes that auto parallelism (4 slots sharing one KV
# cache) wastes VRAM on a single-user GPU.
#
# The model thinks by default (reasoning_effort=xhigh). Very small max_tokens
# values end generation mid-thought, before any visible answer -- use 1024+
# per request (the website's ASSISTANT_MAX_TOKENS default of 1024 is borderline).
export ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:$LD_LIBRARY_PATH"

/workspace/llama.cpp/build/bin/llama-server \
  -m /workspace/models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-Q2_0.gguf \
  --device ROCm0 \
  --gpu-layers all \
  --load-mode none \
  -c 65536 \
  -np 1 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --jinja \
  --host 0.0.0.0 --port 41223
