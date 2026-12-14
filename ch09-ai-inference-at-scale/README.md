# Chapter 9: AI Inference at Scale

## Summary

Chapter 2 traced a single inference request through one GPU. This chapter scales that request up to a production fleet, which behaves more like a factory that turns requests into tokens. Long agent contexts, models too large for one GPU, and mixture-of-experts layers split inference into four operating regimes (prefill, midfill, decode attention, and decode experts), each limited by a different resource. The chapter frames serving as a trade between interactivity and throughput, shows how batching moves a deployment along that frontier, and follows a model as it grows from one GPU to one host to many hosts. It then asks when prefill and decode deserve separate pools of GPUs, and when attention and the feed-forward network do. A full section follows the KV cache as it is handed from prefill to decode, reused across turns, routed to, and parked in cheaper storage tiers. The chapter closes with a map of the software (serving stacks, inference engines, and KV cache layers), two hands-on exercises, and a worked sizing of an agent fleet.

## What you will learn

- The four operating regimes of LLM inference and the resource that bounds each one.
- How to place a deployment on the throughput and interactivity frontier, and which levers move the frontier itself.
- When to separate prefill from decode, and why an attention and FFN split needs different hardware to pay off.
- How to size a KV cache handoff and decide whether to store a cache or recompute it.
- How serving stacks, inference engines, and KV cache layers fit together, and how to choose among them.
- How to measure an engine's frontier and the effect of KV-aware routing on your own hardware.
- How to estimate the number of GPU hosts an agent workload needs for given TTFT and TPOT targets.

## Code in this folder

All listings come from the section "Hands-on: running the inference stack". The chapter's stated setup is one Linux host with two NVIDIA data center GPUs (Hopper or Blackwell), an NVIDIA driver with the NVIDIA Container Toolkit, Docker, Python 3.10 or later, and Git. The model is `Qwen/Qwen3-8B` from Hugging Face; set `HF_TOKEN` if you swap in a gated model. The commands follow each project's documentation as the chapter found it (TensorRT-LLM 1.2 and NVIDIA Dynamo 1.5 are the versions it names). Flag names drift between releases, so if a flag is rejected, check the tool's `--help` output.

| File | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| [`code/install-client-and-run-vllm.sh`](code/install-client-and-run-vllm.sh) | Creates a virtual environment, installs vLLM (for its benchmark client), and starts the vLLM server container on port 8000. A command sequence, not an unattended script: `docker run` stays in the foreground. | Run the lines one at a time in a terminal | Docker, NVIDIA Container Toolkit, one GPU, Python 3.10 or later |
| [`code/frontier_sweep.sh`](code/frontier_sweep.sh) | Sweeps concurrency from 1 to 256 against any OpenAI-compatible server and saves one JSON result per point | `TAG=vllm bash frontier_sweep.sh` from a second terminal while a server is up | The `vllm` client installed, a server on port 8000 |
| [`code/sweep-all-engines.sh`](code/sweep-all-engines.sh) | Repeats the sweep for vLLM, SGLang, and TensorRT-LLM, changing only the server and the `TAG`. A command sequence, not an unattended script: each `docker run` blocks until you stop that server. | Run the lines one at a time, stopping each container before starting the next | Docker, NVIDIA Container Toolkit, one GPU, `frontier_sweep.sh` |
| [`code/plot_frontier.py`](code/plot_frontier.py) | Turns the saved JSON results into a table and a frontier plot (`frontier.png`) | `python plot_frontier.py 1 vllm sglang trtllm` | Python, `matplotlib`, result files from the sweep |
| [`code/run-plot-frontier.sh`](code/run-plot-frontier.sh) | The one-line command that runs the plot script for one GPU and three tags | `bash run-plot-frontier.sh` | As above |
| [`code/install-dynamo.sh`](code/install-dynamo.sh) | Installs Dynamo from PyPI, clones its repository, and starts its supporting services | Run the lines one at a time | Python, Git, Docker with Compose |
| [`code/dynamo-aggregated-kv-router.sh`](code/dynamo-aggregated-kv-router.sh) | Starts a Dynamo frontend with the KV-aware router and two aggregated vLLM workers | Run the lines in one shell; each process goes to the background | Dynamo installed, two GPUs |
| [`code/kv_probe.py`](code/kv_probe.py) | Times the first token for one long document three times: cold, cached, and after filler documents have pushed it out | `python kv_probe.py --base-url http://localhost:8000/v1 --fillers 0` | Python, the `openai` package, a server on port 8000 |
| [`code/run-kv-probe.sh`](code/run-kv-probe.sh) | Installs the `openai` package and runs the probe with no fillers | `bash run-kv-probe.sh` | As above |
| [`code/dynamo-disaggregated-pair.sh`](code/dynamo-disaggregated-pair.sh) | Restarts the workers as one prefill worker and one decode worker | Stop the earlier workers, then run the lines in one shell | Dynamo installed, two GPUs, the frontend still running |
| [`code/dynamo-kvbm-worker.sh`](code/dynamo-kvbm-worker.sh) | Starts a single worker with Dynamo's KV Block Manager keeping evicted blocks in 40 GB of CPU memory | Run after returning to a single aggregated worker behind the KV router | Dynamo installed, one GPU, at least 40 GB of free host memory |

The code is kept as the chapter prints it. Nothing has been tuned or updated for newer releases.

## Study worksheet

See [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab, and answers.
