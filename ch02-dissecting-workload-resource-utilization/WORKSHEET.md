# Chapter 2 Worksheet: Dissecting Workload Resource Utilization

Use this worksheet after reading the chapter. Answers are at the end, hidden by default.

Unless a question says otherwise, use the chapter's running example: a 70B-parameter model with 80 layers, hidden dimension H = 8,192, MLP intermediate dimension I = 28,672, FP16 parameters with an FP32 Adam optimizer, a global batch of 4 million tokens, and a GPU with roughly 2,250 TFLOP/s of peak FP16 compute, 8 TB/s of memory bandwidth and 288 GB of memory.

## Learning objectives

After working through this sheet you should be able to:

1. Define compute, memory capacity, memory bandwidth, communication and I/O, and give the unit used for each.
2. Compute a ridge point and use arithmetic intensity to decide whether an operation is compute-bound or memory-bandwidth-bound.
3. Apply the Hockney model to estimate a transfer time and say which term dominates.
4. Apply the four-step process: decompose, classify, identify overlap, find the critical path.
5. Estimate FLOPs, memory traffic and time for the phases of a training step.
6. Estimate model-state memory with and without ZeRO sharding.
7. Estimate TTFT and TPOT for an inference request and name the resource behind each.
8. Explain how scale, context length, software and architecture move the bottleneck.

## Key terms

| Term | Definition |
| --- | --- |
| FLOP/s | Floating-point operations per second, the unit of compute throughput. |
| Memory capacity | How much data fits on the GPU at one time. |
| Memory bandwidth | How fast data moves between GPU memory and the compute units. |
| Collective | A synchronized communication operation across a group of GPUs, such as all-reduce. |
| MFU | Model FLOP Utilization: useful model FLOPs achieved as a fraction of the GPU's theoretical peak. |
| TTFT | Time to first token, the latency of the prefill phase. |
| TPOT | Time per output token, the latency of each decode step. |
| Arithmetic intensity | Operations performed per byte moved to or from memory, in FLOP/byte. |
| Roofline model | A plot of attainable FLOP/s against arithmetic intensity, bounded by peak compute and by memory bandwidth. |
| Ridge point | The arithmetic intensity at which the two Roofline limits meet; the minimum needed to use the GPU's compute fully. |
| Hockney model | A communication cost model: T = alpha + m / beta, with latency alpha and bandwidth beta. |
| Critical path | The sequence of non-overlapping phases that sets end-to-end wall-clock time. |
| Compute-communication overlap | Running communication (for example gradient all-reduce) while compute that must happen anyway is still in progress. |
| Kernel fusion | Combining elementwise operations with adjacent matrix multiplications to avoid extra round trips to memory. |
| Activation checkpointing | Saving only each layer's input in the forward pass and recomputing internal activations during the backward pass. |
| ZeRO | Zero Redundancy Optimizer: sharding optimizer states, gradients and parameters across data-parallel workers. |
| Two-phase checkpointing | A fast in-memory snapshot followed by an asynchronous write to storage. |
| Grouped-query attention (GQA) | Attention in which several query heads share a smaller number of Key/Value heads, shrinking the KV cache. |
| Critical batch size | The batch size beyond which extra samples give diminishing returns in training efficiency. |
| Exposed communication | Communication time that is not hidden behind compute and so adds directly to step time. |

## Check your understanding

1. (Recall) Name the four resources and say what unit or quantity each is measured by.
2. (Recall) What two hardware limits define a Roofline plot, and what does the region to the left of the ridge point mean?
3. (Reasoning) Why is "is this workload compute-bound or memory-bound?" the wrong question to ask of a whole training job?
4. (Recall) List the four steps of the chapter's analytical process.
5. (Reasoning) Data loading and gradient synchronization both move data, yet in a well-tuned system neither appears on the critical path. What hides each one?
6. (Reasoning) Elementwise operations such as normalization are well under 0.1% of a layer's arithmetic. Why can they still take a noticeable share of wall-clock time, and what is done about it?
7. (Recall) Why does every forward matrix multiplication lead to two in the backward pass?
8. (Reasoning) The optimizer update does trivial arithmetic. Why is it on the critical path, and which resource bounds it?
9. (Recall) What do ZeRO-1, ZeRO-2 and ZeRO-3 each shard?
10. (Reasoning) Explain why TTFT improves with more compute throughput while TPOT improves with more memory bandwidth.
11. (Reasoning) As the data-parallel degree D grows, why does gradient synchronization eventually become exposed, and why can the batch not simply be grown to compensate?
12. (Reasoning) Why does production inference keep tensor parallelism inside a single high-bandwidth domain where possible?

## Worked exercises

### Exercise 1: Ridge point and arithmetic intensity

a. Compute the ridge point for the example GPU from its peak compute and memory bandwidth.
b. For an attention projection of shape [T x H] x [H x H], the chapter simplifies arithmetic intensity to T x H / (2T + H). Evaluate it for a training micro-batch of T = 4,096.
c. Evaluate it for a prefill of T = 1,024 and for a decode step of T = 1.
d. For each of the three cases, say which side of the ridge point it falls on.

### Exercise 2: FLOPs in a training step

The chapter gives the forward pass cost as 2 x P x T FLOPs and the backward pass as 4 x P x T.

a. Compute the backward pass cost for P = 70B and T = 4 million tokens.
b. Compute the forward pass cost for the same step.
c. With full activation checkpointing, one extra forward pass is replayed. What is the total for forward, backward and recomputation as a multiple of P x T?
d. The memory cost of storing one activation tensor per layer is L x (B x H) x 2 bytes. Evaluate it for L = 80, a 4,096-token micro-batch and H = 8,192.

### Exercise 3: Gradient synchronization, optimizer update and checkpoint

a. The gradient all-reduce moves about 2 x P elements in FP16. How many GB is that?
b. Using the Hockney model with the latency term neglected, how long does that transfer take at 400 Gb/s (50 GB/s) of effective inter-node bandwidth, if done in isolation?
c. The optimizer reads and writes 12 x P bytes of optimizer state plus 2 x P bytes of gradients. How much memory traffic is that, and how long does it take at 8 TB/s?
d. A synchronous checkpoint of roughly 1 TB at 25 GB/s of storage throughput stalls training for how long?
e. Which of b, c and d can be hidden behind other work, and by what technique?

### Exercise 4: Model-state memory and ZeRO

For mixed-precision training with Adam the chapter gives 16 x P bytes of model state: 2P for FP16 parameters, 2P for FP16 gradients and 12P for FP32 optimizer state.

a. Compute the total for P = 70B and compare it with the 288 GB on one GPU.
b. With ZeRO-1 the requirement becomes 4P + 12P / D. Evaluate it for D = 64.
c. With ZeRO-3 it becomes as little as 16P / D. Evaluate it for D = 64 and state the reduction factor.

### Exercise 5: One inference request

The request has a 1,024-token prompt and 256 generated tokens, served on one GPU.

a. Compute the prefill cost in FLOPs using 2 x P x T.
b. At the chapter's effective throughput of about 1,100 TFLOP/s, estimate TTFT.
c. Each decode step must load 140 GB of weights at 8 TB/s. Estimate TPOT.
d. Estimate total decode time for 256 tokens and compare it with TTFT.
e. With grouped-query attention, each token adds 2 x 80 x 8 x 128 x 2 bytes to the KV cache. Compute the per-token size, then the size for the 1,024-token prompt. How much larger would it be with 64 KV heads instead of 8?

## Hands-on lab

This chapter has no code, so the lab is a spreadsheet or calculator exercise built from the chapter's formulas.

**Goal:** build a bottleneck calculator and use it to find where an operation crosses from memory-bound to compute-bound.

1. Create input cells for peak compute (TFLOP/s), memory bandwidth (TB/s), H, P and T. Fill them with the chapter's running example.
2. Add a cell for the ridge point (peak compute divided by memory bandwidth) and confirm it against Exercise 1a.
3. Add a cell for arithmetic intensity using T x H / (2T + H) and a cell that prints "compute-bound" or "memory-bound" by comparing it with the ridge point.
4. Sweep T through 1, 16, 64, 256, 1,024 and 4,096. Record the arithmetic intensity and regime at each value.
5. Solve for the T at which arithmetic intensity equals the ridge point. This is the smallest number of tokens processed together that keeps this operation compute-bound on this GPU.
6. Add a decode block: weight bytes (2 x P for FP16) divided by memory bandwidth gives TPOT. Then change bytes per weight to 1 (FP8) and note how TPOT changes. Relate your result to what the chapter says about quantization.
7. Add a Hockney block: message size, alpha and beta as inputs, T = alpha + m / beta as output. Reproduce the 280 GB at 50 GB/s case with alpha set to zero.
8. Write a short paragraph: which input would you change to improve TTFT, and which to improve TPOT?

The calculator is a back-of-envelope tool. It tells you which resource bounds an operation, not what a real system will measure.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Compute, measured in FLOP/s. Memory, measured as capacity (bytes that fit) and bandwidth (bytes per second between memory and compute units). Communication, the data movement between GPUs, characterized by link bandwidth and latency. I/O, the movement of data between the cluster and storage or the outside world, characterized by sustained read and write throughput.
2. A horizontal ceiling at the GPU's peak compute throughput and a diagonal line whose slope is the peak memory bandwidth. Operations to the left of the ridge point are memory-bandwidth-bound; those to the right are compute-bound.
3. Training is a pipeline of phases that stress different resources: forward and backward passes are compute-bound, gradient synchronization is communication-bound, the optimizer update is memory-bandwidth-bound and checkpointing is storage-bound. Some phases overlap. The answer depends on the phase, and the real bottleneck is the slowest phase that cannot be hidden behind another.
4. Decompose the workload into sequential and concurrent phases; classify each phase by its dominant resource using the matching tool; identify which phases can overlap; find the critical path of non-overlapping phases.
5. Data loading is hidden by prefetching: asynchronous loaders fetch the next batch while the GPU works on the current one. Gradient synchronization is hidden by compute-communication overlap: the all-reduce for layers whose backward pass is done runs while the backward pass continues on other layers.
6. They do very little arithmetic per byte, so the compute units wait on memory. In the chapter's example one normalization of a token's hidden vector reads and writes 16 KB each way, which takes about 4 nanoseconds at 8 TB/s against about 30 picoseconds of arithmetic. Kernel fusion combines these operations with adjacent matrix multiplications to avoid the extra round trip to memory.
7. At each layer two gradients are needed: one with respect to the layer's inputs, which is passed to the previous layer, and one with respect to the layer's weights, which is used for the update. Each is a matrix multiplication of the same shape as the forward one.
8. It cannot overlap with anything and must finish before the next forward pass begins. It is memory-bandwidth-bound because it reads and writes a very large volume of state while doing only a few operations per parameter.
9. ZeRO-1 shards the optimizer states. ZeRO-2 also shards the gradients. ZeRO-3 also shards the parameters.
10. Prefill processes many tokens at once, so its matrix multiplications have high arithmetic intensity and sit above the ridge point; time is set by compute throughput. Decode processes one token, with arithmetic intensity near 1 FLOP/byte, but still has to load every weight from memory, so time is set by memory bandwidth.
11. Compute per GPU shrinks as each replica handles a smaller share of the batch, but the all-reduce volume per step stays the same. Eventually the network cannot finish reducing gradients before the backward pass completes, and the remainder is exposed. The batch cannot be grown in proportion to D because it is bounded by the critical batch size, beyond which additional samples give diminishing returns.
12. With tensor parallelism every layer needs all-reduces whose results feed directly into the next layer, so they cannot be hidden. During decode the messages are tiny and the fixed latency per collective dominates. Inside one fast intra-server domain that latency is negligible, but across servers it rises by an order of magnitude and accumulates over every layer for every token.

### Worked exercises

**Exercise 1**

a. 2,250 TFLOP/s divided by 8 TB/s = about 281 FLOP/byte.
b. 4,096 x 8,192 / (2 x 4,096 + 8,192) = 33,554,432 / 16,384 = 2,048, which the chapter rounds to roughly 2,000 FLOP/byte.
c. T = 1,024: 1,024 x 8,192 / (2,048 + 8,192) = 8,388,608 / 10,240 = about 819 FLOP/byte. T = 1: 8,192 / 8,194 = about 1 FLOP/byte.
d. T = 4,096 and T = 1,024 are both well above 281, so compute-bound. T = 1 is far below, so memory-bandwidth-bound.

**Exercise 2**

a. 4 x 70 x 10^9 x 4 x 10^6 = 1.12 x 10^18 FLOPs, the chapter's "roughly 1.1 x 10^18".
b. 2 x 70 x 10^9 x 4 x 10^6 = 5.6 x 10^17 FLOPs.
c. 2 + 4 + 2 = 8 x P x T.
d. 80 x 4,096 x 8,192 x 2 bytes = about 5.4 x 10^9 bytes, the chapter's "about 5 GB per micro-batch".

**Exercise 3**

a. 2 x 70 x 10^9 elements x 2 bytes = 280 GB.
b. 280 GB / 50 GB/s = 5.6 seconds.
c. 14 x 70 x 10^9 bytes = 980 GB. 980 GB / 8,000 GB/s = about 0.12 seconds, or roughly 120 milliseconds.
d. 1,000 GB / 25 GB/s = about 40 seconds.
e. The gradient transfer in b can be hidden by overlapping the all-reduce with the backward pass. The checkpoint in d can be hidden by two-phase checkpointing (in-memory snapshot, then asynchronous persist). The optimizer update in c cannot be hidden and stays on the critical path.

**Exercise 4**

a. 16 x 70 x 10^9 bytes = 1,120 GB, about 1.12 TB. That is nearly four times the 288 GB of one GPU, so the state must be partitioned.
b. 4 x 70 + 12 x 70 / 64 = 280 + 13.1 = about 293 GB.
c. 16 x 70 / 64 = 17.5 GB per worker, which is P/4 bytes and a 64x reduction.

**Exercise 5**

a. 2 x 70 x 10^9 x 1,024 = about 1.4 x 10^14 FLOPs.
b. 1.4 x 10^14 / 1.1 x 10^15 = about 0.13 seconds, or 130 milliseconds.
c. 140 GB / 8,000 GB/s = 17.5 milliseconds per token.
d. 256 x 17.5 ms = 4.48 seconds, roughly 34 times the 130 ms prefill.
e. 2 x 80 x 8 x 128 x 2 = 327,680 bytes, about 320 KB per token. For 1,024 tokens that is about 335 MB, which the chapter rounds to approximately 320 MB. With 64 KV heads it would be 8 times larger, about 2.5 MB per token.

### Hands-on lab

- Ridge point: about 281 FLOP/byte.
- Sweep of T x H / (2T + H) with H = 8,192: T = 1 gives about 1; T = 16 gives about 16; T = 64 gives about 63; T = 256 gives about 241; T = 1,024 gives about 819; T = 4,096 gives 2,048. The first four are memory-bound on this GPU and the last two are compute-bound.
- Crossover: setting T x H / (2T + H) = 281 gives T = 281 x H / (H - 562) = about 302 tokens.
- Decode: 140 GB / 8 TB/s = 17.5 ms per token in FP16. At 1 byte per weight the weight volume halves to 70 GB and the estimate halves to about 8.75 ms, which is consistent with the chapter's statement that FP8 weights effectively double decode throughput, at some cost in precision.
- Hockney block: 280 GB / 50 GB/s = 5.6 seconds with alpha set to zero.
- Paragraph: TTFT responds to peak compute (more TFLOP/s). TPOT responds to memory bandwidth, a smaller model, or fewer bytes per weight through quantization.

</details>
