# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "KV-aware routing and disaggregation with Dynamo"
# Note: starts one prefill worker and one decode worker as background jobs.
# The chapter stops the earlier workers first and keeps the frontend running.

CUDA_VISIBLE_DEVICES=0 python -m dynamo.vllm --model Qwen/Qwen3-8B \
  --disaggregation-mode prefill &
CUDA_VISIBLE_DEVICES=1 python -m dynamo.vllm --model Qwen/Qwen3-8B \
  --disaggregation-mode decode &
