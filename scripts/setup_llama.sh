#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=7aca0d2ea8d92b56911233b822db01f9fbb1ae50
mkdir -p runtime
if [[ ! -d runtime/llama.cpp/.git ]]; then
    git clone https://github.com/ggml-org/llama.cpp.git runtime/llama.cpp
fi
git -C runtime/llama.cpp checkout "$revision"
cmake -S runtime/llama.cpp -B runtime/llama.cpp/build \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA="${GGML_CUDA:-ON}" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF "$@"
cmake --build runtime/llama.cpp/build --target llama-embedding -j 4
