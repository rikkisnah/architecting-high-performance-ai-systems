# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "KV-aware routing and disaggregation with Dynamo"
# Note: starts a frontend and two workers as background jobs of the current shell.

python -m dynamo.frontend --http-port 8000 --router-mode kv &
CUDA_VISIBLE_DEVICES=0 python -m dynamo.vllm --model Qwen/Qwen3-8B &
CUDA_VISIBLE_DEVICES=1 python -m dynamo.vllm --model Qwen/Qwen3-8B &
