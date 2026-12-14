# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "Measuring the frontier with vLLM, SGLang, and TensorRT-LLM"
# Note: a command sequence, not a script to run unattended. Each docker run
# stays in the foreground while its server is up; stop one server before
# starting the next, and run each sweep from a second terminal.

TAG=vllm bash frontier_sweep.sh
docker run --gpus device=0 --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:latest python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B --host 0.0.0.0 --port 8000
TAG=sglang bash frontier_sweep.sh
docker run --gpus device=0 --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  nvcr.io/nvidia/tensorrt-llm/release:1.2.0 \
  trtllm-serve Qwen/Qwen3-8B --host 0.0.0.0 --port 8000
TAG=trtllm bash frontier_sweep.sh
