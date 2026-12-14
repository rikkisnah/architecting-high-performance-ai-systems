# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "KV-aware routing and disaggregation with Dynamo"
# Note: a single aggregated worker; the frontend with the KV router must already be running.

DYN_KVBM_CPU_CACHE_GB=40 python -m dynamo.vllm \
  --model Qwen/Qwen3-8B --connector kvbm
