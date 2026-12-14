# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "KV-aware routing and disaggregation with Dynamo"

pip install "ai-dynamo[vllm]"
git clone https://github.com/ai-dynamo/dynamo.git
docker compose -f dynamo/deploy/docker-compose.yml up -d
