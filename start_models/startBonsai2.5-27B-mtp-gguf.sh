#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container.
# Ternary Bonsai 2.5 27B, Q2_0-mtp file (7.91GB) with speculative decoding:
# the MTP head inside the file drafts up to 3 tokens per step, and the main
# model verifies them. Output is the same as without drafting (the model
# card reports a lossless check); decode is faster when drafts are accepted.
#
# -m points at the -mtp file itself, not at a separate draft. The server
# builds the draft context from the target model when --spec-type draft-mtp
# is set, so the head must be in -m. Confirmed: the -mtp file has
# qwen35.nextn_predict_layers, the base Q2_0 file does not.
#
# Measured on NVIDIA only (model card). Nothing is measured on gfx906 yet --
# check the generation speed against startBonsai2.5-27B-gguf.sh on this card.
#
# Trade-off: drafting slows prefill. The card advises turning MTP off for
# long prompts with short answers. Use startBonsai2.5-27B-gguf.sh for that
# workload.
#
# Context math: 16 of 64 layers are full attention (4 KV heads, head dim 256),
# so q8_0 KV costs ~34KB per token. -c 92160 (90K) needs ~3.0GB of cache. With
# 7.91GB of weights that leaves about 4-5GB for compute buffers and the draft
# context. Watch `rocm-smi --showmeminfo vram` after load; lower -c if it sits
# near the limit. -np 1 keeps the whole context in one slot.
export ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:$LD_LIBRARY_PATH"

/workspace/llama.cpp/build/bin/llama-server \
  -m /workspace/models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf \
  --device ROCm0 \
  --gpu-layers all \
  --load-mode none \
  -c 162500 \
  -np 1 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type draft-mtp \
  --spec-draft-n-min 0 \
  --spec-draft-n-max 3 \
  --spec-draft-p-min 0.1 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --jinja \
  --host 0.0.0.0 --port 41223
