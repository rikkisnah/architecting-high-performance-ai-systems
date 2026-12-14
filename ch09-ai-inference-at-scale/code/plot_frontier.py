# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "Measuring the frontier with vLLM, SGLang, and TensorRT-LLM"
"""Plot the throughput-interactivity frontier from vllm bench output."""
import glob
import json
import re
import sys

import matplotlib.pyplot as plt

gpus = int(sys.argv[1]) if len(sys.argv) > 1 else 1
tags = sys.argv[2:] or ["vllm"]
fig, ax = plt.subplots(figsize=(7, 4.5))
for tag in tags:
    rows = []
    for path in glob.glob(f"{tag}_c*.json"):
        r = json.load(open(path))
        conc = int(re.search(r"_c(\d+)\.json$", path).group(1))
        rows.append((conc, 1000 / r["median_tpot_ms"],
                     r["output_throughput"] / gpus,
                     r["p99_ttft_ms"], r.get("request_goodput")))
    rows.sort()
    print(f"\n{tag}: conc  tok/s/user  tok/s/GPU  P99 TTFT ms  goodput")
    for conc, user, gpu, ttft, good in rows:
        print(f"{conc:>10d} {user:>11.1f} {gpu:>10.0f} {ttft:>12.0f}"
              f"  {good if good is not None else '-'}")
    ax.plot([r[1] for r in rows], [r[2] for r in rows], "o-", label=tag)
ax.set_xlabel("Tokens/s per user (1 / median TPOT)")
ax.set_ylabel("Output tokens/s per GPU")
ax.set_yscale("log")
ax.legend()
fig.tight_layout()
fig.savefig("frontier.png", dpi=150)
