#!/usr/bin/env bash
# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "Measuring the frontier with vLLM, SGLang, and TensorRT-LLM"
# Sweep concurrency against any OpenAI-compatible server.
URL=${URL:-http://localhost:8000}
MODEL=${MODEL:-Qwen/Qwen3-8B}
TAG=${TAG:-vllm}
IN=${IN:-1024}
for c in 1 4 16 64 128 256; do
  vllm bench serve --backend openai --base-url "$URL" \
    --model "$MODEL" --dataset-name random \
    --random-input-len "$IN" --random-output-len 256 --ignore-eos \
    --max-concurrency "$c" --num-prompts $(( c < 8 ? 64 : c * 8 )) \
    --goodput ttft:2000 tpot:50 \
    --save-result --result-filename "${TAG}_c${c}.json"
done
