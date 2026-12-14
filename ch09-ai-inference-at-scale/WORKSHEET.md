# Chapter 9 Worksheet: AI Inference at Scale

Work through this after reading the chapter. The numeric exercises reuse the chapter's own conventions: Llama-70B weights are FP16 (140 GB), DeepSeek-V3 weights are FP8 (about 671 GB), and every KV cache is BF16 unless stated. A B300 has 288 GB of HBM, 8 TB/s of HBM bandwidth, and 2,250 TFLOP/s of dense FP16 compute, of which 50% is assumed to be sustained. Each GPU has its own 800 Gb/s NIC, about 100 GB/s. Answers are at the end, hidden by default.

## Learning objectives

After completing this worksheet you should be able to:

1. Name the four operating regimes of LLM inference and the resource that limits each.
2. Compute decode step time, per-user rate, and per-GPU throughput at a given batch size, and explain the shape of the throughput and interactivity frontier.
3. Describe what changes at each step from one GPU to one host to many hosts, and which traffic belongs on which network.
4. List the benefits and costs of prefill and decode disaggregation, and say when an attention and FFN split is worth adding.
5. Size a KV cache from its attention design and context length, and compare reloading it with recomputing it.
6. Explain prefix reuse and cache-aware routing, and place the serving stacks, engines, and KV cache layers in one picture.
7. Size the decode and midfill pools of an agent fleet from TTFT and TPOT targets.

## Key terms

| Term | Definition |
| --- | --- |
| TTFT | Time to first token; it covers prefill and midfill. |
| TPOT | Time per output token; it covers decode. |
| KV cache | The stored keys and values of every earlier token, written by prefill and extended by each decode step. |
| Prefill | Processing a large block of new tokens against little or no cached context; compute-bound. |
| Midfill | Appending a block of new tokens to a long cached context; engines treat it as a prefill with a prefix-cache hit. |
| Decode attention | The per-token attention step that reads a request's whole private KV cache; bandwidth-bound. |
| Decode experts | The per-token MoE expert step, which is stateless and bandwidth-bound on weights that are rarely reused across a batch. |
| Goodput | Requests per second completed while meeting both the TTFT and TPOT targets. |
| Throughput and interactivity frontier | The curve of batch sizes on which neither tokens per second per user nor tokens per second per GPU can improve without hurting the other. |
| Continuous batching | Scheduling at every decode step so requests join and leave the running batch independently. |
| Chunked prefill | Splitting a long prefill into pieces that ride along with decode steps, which bounds the stall it causes. |
| Tensor parallelism (TP) | Splitting attention heads and dense FFN matrices across GPUs, with an all-reduce after each block. |
| Expert parallelism (EP) | Spreading MoE experts across GPUs, with dispatch and combine all-to-all exchanges in each MoE layer. |
| PD disaggregation | Giving prefill and midfill one pool of GPUs and decode another, with the KV cache moved between them. |
| AFD | Attention and FFN disaggregation: running attention (with the KV cache) and the FFN on separate groups of GPUs. |
| Prefix reuse | Reusing the cached KV of a prefix for any request that starts with the same tokens on the same model. |
| Cache-aware router | A router that scores each worker by how much of a request's prefix it already holds, weighed against its load. |
| KV connector | The engine interface through which the serving stack and KV cache layer move cache blocks in and out. |
| Little's law | The number of items being served equals the arrival rate times the time each item spends in service. |

## Check your understanding

1. The Chapter 2 request rested on four simplifications that production serving breaks. What are they?
2. Name the four operating regimes and say what each wants from the hardware.
3. For dense Llama-70B, batching 64 requests makes every weight byte serve 64 tokens. Why does the same batch help DeepSeek-V3's decode so much less?
4. What two rates describe the serving trade-off, and how does goodput combine them with latency targets?
5. What is the flaw in continuous batching, and how does chunked prefill reduce it? What does chunked prefill cost?
6. Name the three kinds of lever that move the whole frontier outward rather than sliding along it. What limits the first one?
7. State the placement rule for traffic between the scale-up fabric and the scale-out network, with one example of each kind of traffic.
8. Give the four ways prefill and decode disaggregation pays off and the three costs it brings.
9. Under what condition does attention and FFN disaggregation pay off? What did the simulation study find when attention and FFN were split on commercial GPUs without also splitting prefill from decode?
10. Why is the KV transfer largely hidden during prefill but exposed during midfill?
11. Why does round-robin load balancing defeat prefix caching in a fleet? What does a cache-aware router do instead, and what problem does pure affinity create?
12. What events invalidate an entire tree of cached KV blobs, and why do existing blobs otherwise never change?

## Worked exercises

### Exercise 1: How big is a KV cache?

Llama-70B uses grouped-query attention with 8 KV heads, 80 layers, a head dimension of 128, and 2 bytes per value. Both keys and values are cached.

1. Compute the KV cache per token.
2. Compute the cache for the 1,024-token prompt, and for a 128,000-token context.
3. About 140 GB of the B300's HBM is left for KV cache. How many 128,000-token contexts fit?
4. DeepSeek-V3's MLA cache is about 70 KB per token in BF16. What is it at 128,000 tokens, and at 1 million tokens? Compare the 1 million token figure with the GQA cache at the same length and with the B300's 288 GB of HBM.

### Exercise 2: Walking along the frontier

Llama-70B runs on one B300 with Chapter 2-sized requests, each holding about 0.4 GB of KV cache. Each decode step runs the weight multiplies and then attention; each takes the longer of its read time at 8 TB/s and its compute time at 50% of peak, and the step is the sum of the two.

1. Batch 1: compute the step time from the 140 GB weight read, and the tokens per second.
2. Batch 64: the step also reads the batch's KV cache. Compute the KV bytes, the step time, the per-user rate, and the per-GPU rate.
3. Batch 256: the weight multiplies need 3.6 × 10¹³ FLOPs and attention reads 105 GB of KV cache. Compute the compute time for the weights, show that it exceeds the weight read time, then compute the step time, the per-user rate, and the per-GPU rate.
4. From batch 1 to batch 256, by what factor does per-GPU throughput grow and by what percentage does per-user rate fall?
5. With 128,000-token contexts the GPU runs out of KV space at batch 3. Compute the bytes read per step, the step time, and the GPU's token rate.

### Exercise 3: Hand off, reload, or recompute?

A 128,000-token Llama-70B context has a 41 GB KV cache. DeepSeek-V3's MLA cache for the same length is 9 GB.

1. How long does each cache take to cross one 800 Gb/s NIC (about 100 GB/s)? How long when striped across a host's eight NICs?
2. A turn adds 1,000 tokens to the 128,000-token Llama-70B context. On a cache miss the worker recomputes all 129,000 tokens, about 4.0 × 10¹⁶ FLOPs. How long is that on the B300 at 50% of peak?
3. Compare that recompute with a 0.4 s reload from a tier that can feed one NIC at full rate.
4. From a shared file system that serves 3 GB/s per client, how long does the 41 GB reload take, and how does that compare with recomputing?

### Exercise 4: How many tokens does each expert see?

DeepSeek-V3 has 256 routed experts per MoE layer and each token visits 8 of them.

1. At decode batch 64, how many routing choices does one layer make? The chapter estimates these land on about 222 of the 256 experts. How many tokens does each loaded expert serve?
2. An 8,192-token prefill: how many routing choices per layer, and how many tokens per expert?
3. A 1,000-token midfill: how many tokens per expert?
4. Eight attention replicas at batch 32 pool their tokens in front of one shared expert bank. How many tokens are pooled, and about how many does each expert see?

### Exercise 5: Sizing an agent fleet

A service runs 10,000 concurrent agent sessions on DeepSeek-V3 with 128K-token contexts on eight-GPU B300 hosts. Targets are a 25 ms TPOT and a 2 s TTFT. Each turn appends 1,000 tokens and generates 500, and each session then waits 120 s. Use the chapter's per-step figures: at decode batch 6, reading weights takes about 9.9 ms, attention math about 11.7 ms, and expert dispatch and combine about 2.9 ms. Midfill takes about 0.95 s per turn on one GPU.

1. Compute the decode step time at batch 6 and the time to decode 500 tokens.
2. Compute the time for one full cycle of a session (midfill, decode, wait) and the turn rate across all sessions. Use about 1 s for midfill, as the chapter does.
3. Use Little's law to find how many sessions are decoding at any moment.
4. At 80% occupancy of the 6-sequence limit, how many decode GPUs and hosts are needed?
5. How many GPUs does midfill keep busy on average, and how many GPUs and hosts does it need at 80% occupancy?
6. What is the total host and GPU count, the output token rate, and the rate per GPU?
7. At an assumed $6 per GPU-hour, what is the cost per million output tokens?

## Hands-on lab: measure the frontier, then watch a prefix come back

This lab uses the files in [`code/`](code/) and follows the chapter's hands-on section. You need one Linux host with two NVIDIA data center GPUs, Docker with the NVIDIA Container Toolkit, Python 3.10 or later, and Git. Record your own measurements; no expected numbers are given because they depend on your hardware and software versions.

**Part A: the frontier**

1. Follow [`code/install-client-and-run-vllm.sh`](code/install-client-and-run-vllm.sh) to install the client and start the vLLM server.
2. When the server reports it is ready, run `TAG=vllm bash frontier_sweep.sh` from a second terminal ([`code/frontier_sweep.sh`](code/frontier_sweep.sh)). It holds the input at 1,024 tokens and the output at 256, raises concurrency from 1 to 256, and counts as goodput only requests that meet a 2 s TTFT and a 50 ms TPOT.
3. Stop the container and repeat for SGLang and TensorRT-LLM using the commands in [`code/sweep-all-engines.sh`](code/sweep-all-engines.sh).
4. Run `python plot_frontier.py 1 vllm sglang trtllm` ([`code/plot_frontier.py`](code/plot_frontier.py)) and open `frontier.png`.
5. Rerun one engine with `IN=32768` and a different `TAG`, then plot it next to the short-context run.

**Part B: routing, disaggregation, and the KV cache layer**

1. Follow [`code/install-dynamo.sh`](code/install-dynamo.sh), then start the frontend and two workers with [`code/dynamo-aggregated-kv-router.sh`](code/dynamo-aggregated-kv-router.sh).
2. Run the probe with no fillers using [`code/run-kv-probe.sh`](code/run-kv-probe.sh) and note the cold and warm times.
3. Restart the frontend with `--router-mode round-robin` and run the probe several times.
4. Stop the workers and restart them with [`code/dynamo-disaggregated-pair.sh`](code/dynamo-disaggregated-pair.sh). Rerun the sweep and the probe unchanged against port 8000.
5. Set `--fillers` so that the filler documents exceed the KV capacity the worker prints at startup (vLLM logs it as the GPU KV cache size in tokens; each default filler holds roughly 24,000 tokens). Run the probe on a plain worker.
6. Go back to a single aggregated worker behind the KV router, started with [`code/dynamo-kvbm-worker.sh`](code/dynamo-kvbm-worker.sh), and run the same probe again.

Questions to answer in your lab notes:

- Which engine's curve lies furthest up and to the right? At what concurrency does the P99 TTFT column pass 2 s, and where does goodput stop growing?
- What happened to the frontier with 32,768-token inputs, and which effect from the chapter explains it?
- With the KV router, how did the warm time compare with the cold time? What changed under round-robin, and why?
- On a plain worker, how did the "after" time compare with the cold time? What changed with the KV Block Manager, and which trade from the chapter does the gap measure?

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. The prompt was short. The request stood alone, so its KV cache was thrown away when it finished. The model fit on one GPU, so no work crossed a GPU boundary. The model was dense, so every token used every weight.
2. Prefill is compute-bound and wants FLOPs. Decode attention is bandwidth-bound and wants memory capacity and bandwidth close to its private KV cache. Decode experts are bandwidth-bound on rarely reused weights and want many tokens gathered in front of each expert. Midfill reads the whole cached KV like decode but batches its new tokens through the weights like prefill, so it wants a balance of all three.
3. In an MoE layer each token visits only a few experts. At batch 64 the 512 routing choices per layer land on about 222 of the 256 experts, so the step reads close to 600 GB of weights, yet each loaded expert serves only about 2.3 tokens. Batching mostly adds expert weight traffic instead of reusing the same bytes.
4. Tokens per second per user (the inverse of TPOT) measures interactivity; tokens per second per GPU measures throughput and therefore cost. Goodput is the requests per second a deployment completes while meeting both its TTFT and TPOT targets.
5. A prefill that joins the batch stalls every decode stream in it: a 1,024-token prefill of 130 ms delays every user's next token by that much, and a 128K-token prefill stalls them for tens of seconds. Chunked prefill splits a long prefill into pieces that ride along with decode steps, which bounds the stall, but it lengthens TTFT and rereads the growing KV cache with every chunk.
6. Lower precision (fewer bytes read per step), speculative decoding and multi-token prediction (several tokens per weight read), and kernel work such as CUDA graphs and fused attention (less fixed per-step overhead). Lower precision is limited by accuracy, and the limit depends on the workload.
7. Frequent, latency-sensitive traffic stays inside the strongest scale-up fabric, for example TP reductions and expert dispatch and combine. Compact or amortized transfers cross the scale-out network, for example pipeline activations and KV handoffs.
8. Benefits: no interference (decode never stalls behind a prefill or midfill), separate parallelism layouts for each phase, independent scaling of each pool, and hardware matched to each phase. Costs: the KV handoff sits on the TTFT path, the pools must be kept balanced, and it needs scale because in a small fixed setup one slow stage strands capacity in the other.
9. It pays off only when attention and the FFN run on different hardware, so that attention gets cheap memory capacity and bandwidth and the FFN cheap compute. In the simulations, splitting attention from the FFN without also splitting prefill from decode never beat aggregated serving; on commercial GPUs its best result was 0.96 times.
10. Prefill computes one layer at a time, so the worker can send layer k's KV cache while it computes layer k+1, and the long compute hides the transfer; only the last layer's transfer is exposed. In midfill the cached context must reach the worker before attention can read it, and a few new tokens add little compute to hide that load behind, so the load time shows up in TTFT.
11. A prefix hits only if the request lands on the worker that holds it, and round-robin scatters a conversation's turns across workers so nearly every turn misses. A cache-aware router scores each worker by how many of the request's tokens it already holds and weighs that against how busy the worker is, using events that workers publish as they store and evict blocks. Pure affinity concentrates load, for example sending every request with a popular system prompt to one worker, so routers cap affinity with load and replicate hot prefixes.
12. Any change to the model weights, a LoRA adapter, or the tokenizer invalidates the whole tree, because the same tokens no longer produce the same keys and values. Otherwise blobs are immutable because a causal transformer only reads forward: a new turn reads existing blobs and appends new ones, editing an earlier message starts a new branch, and compaction starts a new root.

### Exercise 1

1. 2 × 80 × 8 × 128 × 2 bytes = 327,680 bytes, which the chapter rounds to 320 KB per token.
2. 1,024 tokens × 320 KB ≈ 320 MB. 128,000 tokens × 320 KB ≈ 41 GB.
3. 140 ÷ 41 ≈ 3.4, so three contexts fit.
4. 128,000 × 70 KB ≈ 9 GB. 1,000,000 × 70 KB = 70 GB. The GQA cache at 1 million tokens is 320 GB, which is more than the B300's entire 288 GB of HBM, while the MLA cache is under a quarter of it.

### Exercise 2

1. 140 GB ÷ 8,000 GB/s = 17.5 ms. 1 ÷ 0.0175 s ≈ 57 tokens per second for both the user and the GPU.
2. 64 × 0.4 GB ≈ 26 GB. (140 + 26) ÷ 8,000 ≈ 21 ms. Per user: 1 ÷ 0.021 ≈ 48 tokens per second. Per GPU: 64 × 48 ≈ 3,100 tokens per second.
3. Sustained compute is 50% of 2,250 TFLOP/s = 1.125 × 10¹⁵ FLOP/s. 3.6 × 10¹³ ÷ 1.125 × 10¹⁵ = 32 ms, which is longer than the 17.5 ms weight read, so compute sets the pace for the weights. Attention: 105 ÷ 8,000 ≈ 13 ms. Step ≈ 32 + 13 = 45 ms. Per user: about 22 tokens per second. Per GPU: 256 ÷ 0.045 ≈ 5,700 tokens per second.
4. 5,700 ÷ 57 = 100 times the throughput. Per-user rate falls from 57 to 22, a drop of about 60%.
5. 140 + 3 × 41 = 263 GB. 263 ÷ 8,000 ≈ 33 ms. Three tokens per 33 ms is about 90 tokens per second, about 60 times less than the short-context case.

### Exercise 3

1. GQA: 41 ÷ 100 ≈ 0.4 s on one NIC; 41 ÷ 800 ≈ 50 ms on eight. MLA: 9 ÷ 100 = 90 ms on one NIC; 9 ÷ 800 ≈ 11 ms on eight.
2. 4.0 × 10¹⁶ ÷ 1.125 × 10¹⁵ ≈ 35 s.
3. 35 ÷ 0.4 ≈ 88, so reloading beats recomputing by almost 90 times.
4. 41 ÷ 3 ≈ 14 s. 35 ÷ 14 = 2.5, so reloading is still about 2.5 times faster than recomputing, but no longer decisive.

### Exercise 4

1. 64 × 8 = 512 choices. 512 ÷ 222 ≈ 2.3 tokens per loaded expert.
2. 8,192 × 8 = 65,536 choices. 65,536 ÷ 256 = 256 tokens per expert.
3. 1,000 × 8 ÷ 256 ≈ 31 tokens per expert.
4. 8 × 32 = 256 tokens pooled. 256 × 8 ÷ 256 = about 8 tokens per expert.

### Exercise 5

1. 9.9 + 11.7 + 2.9 = 24.5 ms, inside the 25 ms target. 500 × 24.5 ms ≈ 12.2 s.
2. About 1 + 12.2 + 120 ≈ 133 s per cycle. 10,000 ÷ 133 ≈ 75 turns per second.
3. 75 × 12.2 ≈ 920 sessions decoding at once.
4. 0.8 × 6 = 4.8 sequences per GPU. 920 ÷ 4.8 ≈ 192 GPUs, which is 24 eight-GPU hosts.
5. 75 × 0.95 ≈ 71 GPUs busy on average. 71 ÷ 0.8 ≈ 90 GPUs, which rounds up to 12 eight-GPU hosts.
6. 24 + 12 = 36 hosts, 288 GPUs. 75 × 500 = 37,500 output tokens per second, about 130 per GPU per second.
7. 288 GPUs × $6 = $1,728 per hour. 37,500 × 3,600 = 135 million tokens per hour. $1,728 ÷ 135 = about $12.80 per million output tokens.

### Hands-on lab

Your numbers will differ, so check your reasoning against the chapter:

- Each engine traces its own frontier, and the one further up and to the right wins at every operating point. The useful end of the curve is where the P99 TTFT passes 2 s and goodput stops growing with concurrency.
- Long contexts collapse the frontier: each request's KV cache takes more memory and every decode step reads all of it, so fewer requests fit and each step takes longer.
- With `--fillers 0` and the KV router, the second request should be much faster than the first because the router sends it back to the worker that holds the prefix. Under round-robin the second request hits only when it happens to land on the same worker.
- On a plain worker the evicted prefix is recomputed, so the third time matches the first. With the KV Block Manager the prefix comes back from CPU memory, so the third time falls between the first two. That gap is the store-or-recompute trade measured on your own hardware.

</details>
