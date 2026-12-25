#!/usr/bin/env bash
# Model sweep for hybrid-v2 (graph mode) on the unseen + enwik corpora. Results -> results.jsonl.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
FILES="unseen/news_2025.txt unseen/arxiv_2026_12.txt enwik/enwik8_1M"
run() {  # model batch
  .venv/bin/python bench/run.py --codec hybrid-v2 --mode graph --model "$1" --batch "$2" \
    --files $FILES --tag sweep-v2 2>&1 | grep -E '^\{|Error|No idle'
}
run meta-llama/Llama-3.2-1B-Instruct 64
run meta-llama/Llama-3.2-1B-Instruct 256
run Qwen/Qwen3-0.6B 64
run Qwen/Qwen3-1.7B 64
run meta-llama/Llama-3.2-3B-Instruct 64
run Qwen/Qwen3-4B-Base 64
run meta-llama/Llama-3.1-8B 64
run meta-llama/Llama-3.1-8B-Instruct 64
