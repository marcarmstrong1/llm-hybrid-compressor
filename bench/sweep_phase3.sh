#!/usr/bin/env bash
# Phase 3 model sweep: small base models in the fastest engine configuration
# (graph + fused Triton CDF + attention bucketing). Results -> results.jsonl, tag sweep-p3.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
FILES="unseen/news_2025.txt unseen/arxiv_2026_12.txt enwik/enwik8_1M"
run() { # model batch [extra args]
  local m=$1 b=$2; shift 2
  .venv/bin/python bench/run.py --codec hybrid-v2 --mode graph --cdf triton --attn-bucket 128 \
    --model "$m" --batch "$b" --files $FILES --tag sweep-p3 "$@" 2>&1 | grep -E '^\{|Error|No idle'
}
for m in HuggingFaceTB/SmolLM2-135M google/gemma-3-270m HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B \
         Qwen/Qwen3-0.6B-Base google/gemma-3-1b-pt meta-llama/Llama-3.2-1B; do
  run "$m" 64; run "$m" 256
done
for m in Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B-Base HuggingFaceTB/SmolLM2-1.7B meta-llama/Llama-3.2-3B \
         Qwen/Qwen3-4B-Base; do
  run "$m" 64; run "$m" 128
done
run meta-llama/Llama-3.1-8B 128 --max-seg-len 1024
