# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "Measuring the frontier with vLLM, SGLang, and TensorRT-LLM"
# Note: a command sequence, not a script to run unattended. docker run stays in
# the foreground while the server is up, so run the sweep from a second terminal.

python -m venv ~/venv && source ~/venv/bin/activate
pip install vllm
docker run --gpus device=0 --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest Qwen/Qwen3-8B
