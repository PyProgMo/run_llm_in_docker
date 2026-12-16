#!/bin/bash
# Run INSIDE the rocm-mi50-714v5 container.
# Builds a second, newer llama.cpp in /workspace/llama.cpp-qwen4 for Qwen 4.
# The existing /workspace/llama.cpp (956591f45, 2026-11-11) stays as it is, so
# the Bonsai/Qwen3.x/GLM start scripts keep running on the build they were
# tested with.
#
# Why: 956591f45 has an early qwen4exp model but not upstream's Qwen 4 support
# (74e7f4465 "model: qwen4", 2026-12-03). Loading the Unsloth GGUF fails with
#   unknown pre-tokenizer type: 'qwen4'
# and the fixes after it matter for this file: fused QKV (#33853, the GGUF has
# attn_qkv_gate), the MTP block (#33702, #33778), the hyper-connection norm on
# the layer's device (#34461, relevant with -ncmoe offload), QSA K/V row lists
# (#33007).
#
# Pinned to upstream master as of 2026-12-14 (e1d0e16f7). To update later:
# change PIN and run again (the clone is reused, only changed files rebuild).
#
# Flags mirror the working gfx906 build (/workspace/llama.cpp/build/CMakeCache.txt).
# Only llama-server is built, tests off: a full build is several times longer.
set -euo pipefail

PIN=e1d0e16f7e9c7cc7917258709e21989f0ecfd093
DIR=/workspace/llama.cpp-qwen4
ROCM_DEVEL=/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel

if [ ! -d "$DIR/.git" ]; then
  # objects shared with the old clone where possible: a smaller download
  git clone --reference-if-able /workspace/llama.cpp --dissociate \
    https://github.com/ggml-org/llama.cpp.git "$DIR"
fi
cd "$DIR"
git fetch origin
git checkout --detach "$PIN"

cmake -S . -B build \
  -DGGML_HIP=ON \
  -DGGML_HIP_MMQ_MFMA=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DAMDGPU_TARGETS=gfx906 \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROCM_DEVEL/lib/cmake" \
  -DCMAKE_HIP_COMPILER="$ROCM_DEVEL/lib/llvm/bin/clang++" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build build -j"$(nproc)" --target llama-server

echo "Built: $DIR/build/bin/llama-server ($(git describe --tags --always))"
LD_LIBRARY_PATH="/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:${LD_LIBRARY_PATH:-}" \
  "$DIR/build/bin/llama-server" --version
