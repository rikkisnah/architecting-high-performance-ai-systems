# Chapter 8 Worksheet: Distributed Training at Scale

Use this worksheet after reading the chapter. Answers are at the end, hidden by default.

Throughout, P is the number of model parameters and N is the number of GPUs (ranks) in a group.

## Learning objectives

After working through this sheet you should be able to:

1. Classify any distributed-training strategy as splitting the input, the state or the computation.
2. Explain how data parallelism keeps replicas identical and how overlap hides its communication.
3. Explain when context parallelism is needed and the two ways to move Key and Value tensors.
4. Compute per-GPU memory and communication volume for each ZeRO stage.
5. Describe how tensor, pipeline and expert parallelism cut a transformer and what each costs.
6. Trace a ring all-reduce and use the two-term cost model to choose between ring and tree.
7. Place tensor, data and pipeline parallelism on the right tier of a cluster network.
8. Distinguish strong from weak scaling and diagnose throughput that fails to scale.
9. Read the parallelism configuration of Megatron-LM, DeepSpeed and PyTorch FSDP.

## Key terms

| Term | Definition |
| --- | --- |
| Data parallelism | Every GPU holds a full model copy and processes a different shard of the batch, then gradients are averaged. |
| Context parallelism (CP) | A single input sequence is split along its length across GPUs. |
| Ring Attention | A context-parallel method that passes Key/Value shards around a ring and overlaps the transfers with attention compute. |
| State parallelism | Sharding the stored model state across GPUs while leaving each GPU's computation unchanged. |
| ZeRO | Zero Redundancy Optimizer: three cumulative stages that shard optimizer states, then gradients, then parameters. |
| Unit | The configurable group of weights (often one transformer layer or a small block) that is reconstructed just in time. |
| Tensor parallelism | Splitting individual matrix multiplications within a layer across GPUs. |
| Pipeline parallelism | Assigning different layers to different GPUs, with activations and gradients passed point to point. |
| Pipeline bubble | Idle time while the pipeline fills and drains; relative cost (p - 1) / m for p stages and m microbatches. |
| 1F1B schedule | One-forward-one-backward: alternating passes so activation memory is capped near the number of stages. |
| Expert parallelism | Placing different experts of a mixture-of-experts model on different GPUs. |
| All-reduce | A collective that combines a value from every GPU and leaves the result on all of them. |
| Reduce-scatter | A collective that combines values but leaves each GPU with only one slice of the result. |
| All-gather | A collective that collects a slice from every GPU and assembles the full set on all of them. |
| All-to-all-v | A collective in which every GPU sends a differently sized parcel to every other GPU. |
| NCCL | NVIDIA's collective communication library, which selects algorithm, protocol and transport for each collective. |
| 3D parallelism | The composition of pipeline, tensor and data parallelism (4D when context parallelism is added). |
| Strong scaling | Adding GPUs to a fixed problem in the hope of finishing proportionally faster. |
| Weak scaling | Growing the model and the GPU count together so each GPU's workload stays roughly constant. |
| FSDP | PyTorch's FullyShardedDataParallel, a native implementation of ZeRO-style sharding. |

## Check your understanding

1. (Recall) What are the three things the chapter says you can split, and in what order should a practitioner reach for them?
2. (Reasoning) In data parallelism each GPU computes different gradients. Why must they be averaged before the optimizer step, and what does bucketing the gradients achieve?
3. (Reasoning) Why does sharding the batch not help when a single long sequence no longer fits, and which part of the transformer forces context-parallel ranks to communicate?
4. (Recall) Give the two reasons the chapter cites for choosing an all-gather approach over a ring for context parallelism in the Llama 3 training run.
5. (Recall) Under mixed-precision training with Adam, what makes up the 16P bytes of model state?
6. (Reasoning) ZeRO stages 1 and 2 cut memory without adding communication, but stage 3 adds some. What is the extra cost and why does it arise?
7. (Reasoning) In the MLP block, why is the first weight matrix split by columns and the second by rows?
8. (Reasoning) Why is tensor parallelism normally confined to the GPUs within one node?
9. (Recall) What is the pipeline bubble, and how do more microbatches and an interleaved schedule each affect it?
10. (Reasoning) Why is an all-reduce described as equivalent to a reduce-scatter followed by an all-gather, and how does ZeRO exploit this?
11. (Reasoning) When is a tree algorithm preferable to a ring for a collective, and why?
12. (Reasoning) Training throughput fails to scale linearly as GPUs are added. According to the chapter, what should you check first and second, and what kinds of remedy are suggested?

## Worked exercises

### Exercise 1: ZeRO memory

a. A 1.5-billion-parameter model is trained with mixed precision and Adam. How much model state does each rank hold under plain data parallelism?
b. A 7.5-billion-parameter model: compute the model state under plain data parallelism.
c. For the same model, give the approximate per-rank state after stage 1 (4P at large N) and after stage 2 (2P at large N).
d. For the same model, compute the per-GPU state under full sharding across 64 ranks.
e. A trillion-parameter model is fully sharded across 1,024 GPUs. Compute the total state and the per-GPU share.

### Exercise 2: Communication volume per step

a. How much data does plain data parallelism communicate per step, in units of P, and which two ring phases make it up?
b. How much do ZeRO stages 1 and 2 communicate?
c. How much does stage 3 communicate, and what is the percentage increase over the baseline?

### Exercise 3: Ring all-reduce

A ring all-reduce over N GPUs takes 2(N - 1) steps, and each GPU sends about 2 x (N - 1)/N x K bytes for a buffer of K bytes. The time model is T = (2K/BW) x (N - 1)/N + 2L(N - 1).

a. For N = 8, how many steps are there and what multiple of K does each GPU send?
b. Repeat for N = 64.
c. What does the bandwidth term approach as N grows, and how does the latency term behave?
d. Use your answers to explain in one or two sentences why the ring suits large gradient buffers but not small messages at large N.

### Exercise 4: Pipeline bubble

The relative bubble cost is (p - 1)/m. The values of m below are illustrative choices, not figures from the chapter.

a. For p = 4 stages and m = 8 microbatches, what is the bubble fraction?
b. Keep p = 4 and raise m to 32.
c. With the interleaved schedule and 2 chunks per device, what does the answer to part a become, and what is paid in return?

### Exercise 5: Scaling results and protocol overhead

a. The Megatron-LM weak-scaling run used 8-way model parallelism and 64-way data parallelism. How many GPUs is that, and what fraction of ideal throughput was lost to communication at the reported 74% efficiency?
b. The trillion-parameter run reported 163 teraFLOP/s per GPU, described as 52% of theoretical peak, on 3,072 GPUs. What per-GPU peak does that imply, and what is the aggregate achieved throughput?
c. NCCL's LL protocol pairs every 4 bytes of data with a 4-byte flag. What fraction of the bytes on the wire is data?
d. LL128 carries 120 bytes of data per 8-byte flag. What fraction is data, and how does it compare with the chapter's approximate figure for recovered bandwidth?

## Hands-on lab

The lab uses the four listings in [code/](code/). They are configuration fragments, so the lab is about reading and reasoning. Nothing here needs a GPU, and no step asks you to run a training job.

### Part A: Megatron-LM launch command

Open [code/megatron_launch.sh](code/megatron_launch.sh).

1. Write down the tensor-parallel, pipeline-parallel and context-parallel sizes.
2. Multiply them to get the number of GPUs one data-parallel replica occupies.
3. The chapter says the data-parallel degree is whatever is left after the other degrees divide the GPU count. What is the data-parallel degree on 64 GPUs? On 512 GPUs?
4. Compare `--nproc_per_node` with the tensor-parallel size. Which placement rule from the composition section does this reflect?
5. The command sets the pipeline size to 4. Which flag would you look at when thinking about the pipeline bubble, and in which direction does the chapter say the bubble moves as you push more microbatches through per step?
6. Identify the flags that request communication-computation overlap, and the flag that the chapter pairs with tensor parallelism as an activation-memory optimization.

### Part B: DeepSpeed configuration

Open [code/ds_config_zero3.json](code/ds_config_zero3.json).

1. Which single field chooses among the ZeRO stages?
2. Using the chapter's stage descriptions, fill in a table for stages 1, 2 and 3 with: what is sharded, per-rank memory at large N, and communication volume per step.
3. Which fields correspond to the overlap and prefetch machinery discussed in the state-parallelism section?
4. Check that the file is valid JSON with a tool you already have, for example `python3 -m json.tool code/ds_config_zero3.json`. The command pretty-prints the file if it parses.

### Part C: PyTorch FSDP

Open [code/fsdp_fully_shard.py](code/fsdp_fully_shard.py) and [code/fsdp_tp_device_mesh.py](code/fsdp_tp_device_mesh.py).

1. In the first file, each layer is wrapped before the root model. Relate this to the chapter's idea of a "unit" that is gathered just before it computes.
2. In the second file, the mesh has shape (8, 8) with axes named `dp` and `tp`. How many GPUs does it describe?
3. Which axis should map to GPUs inside a node and which across nodes, according to the chapter's placement rule? Why?
4. List what you would have to supply before either fragment could run.

### Part D: Compare the idioms

Write three or four sentences comparing how the same decision (how much state to shard, and whether to add tensor parallelism) is expressed in the three frameworks, and what the chapter says now mostly separates them.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. The input, the state and the computation, in that order. Each tier is more invasive than the last, so you escalate only when the previous one runs out of room.
2. The model copies must stay identical or they would drift into different models, so every replica has to apply the same averaged update; the result is equivalent to training on the full batch on one very large GPU. Bucketing lets the all-reduce for each bucket start as soon as its gradients are ready, while the backward pass is still working on earlier layers, so communication is hidden behind compute.
3. The problem is the activations of one example, not many examples, so dividing the batch does nothing. Attention forces communication: each token's query must attend to the keys and values of earlier tokens, some of which live on other GPUs. Feed-forward layers act on each token independently and need no coordination.
4. First, the attention mask was irregular (tokens attend only within their own document), and computing such a mask on every tile of a ring is error-prone, whereas an all-gather gives each rank the whole sequence. Second, the exposed cost is small: with grouped-query attention the Key and Value tensors are much smaller than Q, and all-gather latency grows linearly with sequence length while attention compute grows quadratically.
5. 2P for the FP16 parameters, 2P for the FP16 gradients, and 12P for the optimizer: an FP32 master copy of the parameters, FP32 momentum and FP32 variance at 4P each.
6. With parameters sharded, a rank must gather the parameters it does not own just before use and discard them after, so they are gathered twice per step, once for the forward pass and once for the backward pass. The extra backward-pass all-gather adds P to the baseline 2P. It can be issued ahead of time and overlapped with the previous unit's computation.
7. A column split of the first matrix lets each GPU apply the element-wise nonlinearity to its own complete columns with no synchronization. A row split would require summing contributions from all GPUs before the nonlinearity. The column-partitioned output is exactly what the second multiplication needs if its matrix is split by rows, so the two chain with no communication and only the final output is summed.
8. Its all-reduces sit on the critical path: computation cannot continue until the sum is available, so the communication is fully exposed and never overlapped. That is tolerable only over a very fast link and degrades sharply over slower inter-node networks.
9. It is the unavoidable idle time while the pipeline fills at the start and drains at the end. Its relative cost is (p - 1)/m, so more microbatches make it a smaller fraction. An interleaved schedule gives each GPU several non-contiguous chunks of layers and shrinks the bubble by the number of chunks per device, at the price of proportionally more communication.
10. The reduce-scatter combines the values and leaves each GPU with one reduced slice; the all-gather then shares the slices so every GPU has the full result. ZeRO splits data parallelism's all-reduce into these two halves and shards the model state between them without changing the total volume.
11. For small messages or very large N. The ring's latency term grows linearly with N because it needs N - 1 dependent hops per phase, while a tree's latency grows with log N. The ring remains best for large messages because it is bandwidth-optimal.
12. First the communication-to-computation ratio, then whether each strategy's traffic is on the right link tier. The cause is usually communication that has escaped its intended tier, or fixed overheads that have grown relative to a shrunken per-GPU workload. Suggested remedies adjust the composition: more microbatches to shrink the bubble, a smaller tensor-parallel degree to keep it on-node, or a larger per-GPU batch, in preference to adding more GPUs.

### Worked exercises

**Exercise 1**

a. 16 x 1.5 x 10^9 bytes = 24 GB.
b. 16 x 7.5 x 10^9 bytes = 120 GB.
c. Stage 1: 4 x 7.5 = 30 GB. Stage 2: 2 x 7.5 = 15 GB.
d. 120 GB / 64 = 1.875 GB, the chapter's 1.9 GB.
e. 16 x 10^12 bytes = 16 TB in total; 16 TB / 1,024 = about 15.6 GB per GPU, which fits inside the 32 GB device the chapter mentions.

**Exercise 2**

a. About 2P: a reduce-scatter and an all-gather, each moving P elements.
b. The same 2P: one reduce-scatter of gradients and one all-gather of updated parameters.
c. 3P, because of the additional parameter all-gather. That is a 50% increase.

**Exercise 3**

a. 2 x 7 = 14 steps; 2 x 7/8 = 1.75 K.
b. 2 x 63 = 126 steps; 2 x 63/64 = about 1.97 K.
c. The bandwidth term approaches 2K/BW and stops growing. The latency term 2L(N - 1) grows linearly with N.
d. For a large buffer the bandwidth term dominates and barely changes with N, so the ring is close to the best possible. For a small message the bandwidth term is tiny and the 2(N - 1) fixed-latency steps dominate, which gets worse as N grows.

**Exercise 4**

a. (4 - 1)/8 = 0.375, or 37.5%.
b. 3/32 = about 0.094, or 9.4%.
c. The bubble shrinks by the number of chunks per device: 0.375 / 2 = about 0.19, or 18.75%. The cost is proportionally more communication, because activations cross stage boundaries more often.

**Exercise 5**

a. 8 x 64 = 512 GPUs. 100% - 74% = 26% lost to communication.
b. 163 / 0.52 = about 313 teraFLOP/s implied peak per GPU. Aggregate: 163 x 3,072 = about 500,700 teraFLOP/s, roughly 0.5 exaFLOP/s.
c. 4 / 8 = 50%. This matches the upper end of the 25 to 50% of peak bandwidth the chapter quotes for LL.
d. 120 / 128 = 93.75%, in line with the chapter's figure of about 95%.

### Hands-on lab

**Part A**

1. Tensor-parallel 8, pipeline-parallel 4, context-parallel 2.
2. 8 x 4 x 2 = 64 GPUs.
3. 64 / 64 = 1 on 64 GPUs. 512 / 64 = 8 on 512 GPUs.
4. Both are 8: the tensor-parallel group matches the GPUs in one node. This is the rule that tensor parallelism goes innermost, within a node, on the fastest links.
5. Look at the batch flags (`--micro-batch-size` and `--global-batch-size`), since they determine how many microbatches flow through per step. The bubble fraction (p - 1)/m falls as m rises.
6. `--overlap-grad-reduce` and `--overlap-param-gather` request overlap. `--sequence-parallel` is the activation-memory optimization paired with tensor parallelism.

**Part B**

1. `"stage"` inside `"zero_optimization"`.
2. Table:

| Stage | Sharded | Per-rank memory at large N | Communication per step |
| --- | --- | --- | --- |
| 1 | Optimizer states | 4P | 2P |
| 2 | Optimizer states and gradients | 2P | 2P |
| 3 | Optimizer states, gradients and parameters | 16P / N | 3P |

3. `"overlap_comm"` and `"stage3_prefetch_bucket_size"`.
4. If the file parses, the tool prints the same structure re-indented. A parse error would mean the file was altered.

**Part C**

1. Wrapping each layer makes the layer the group whose parameters are gathered just before it runs and released after, which is the chapter's "unit". Finer units keep less memory resident but issue more collectives.
2. 8 x 8 = 64 GPUs.
3. `tp` maps to the GPUs inside a node and `dp` across nodes. Tensor parallelism's exposed, latency-sensitive all-reduces need the fast intra-node links, while sharded data-parallel traffic tolerates the slower inter-node network.
4. For the first fragment: a built `model` with a `layers` attribute and a distributed training setup. For the second: the imports for `init_device_mesh`, `parallelize_module` and `fully_shard`, a `model`, a tensor-parallel plan `tp_plan`, and a cluster matching the mesh shape.

**Part D**

A good answer notes that Megatron-LM declares each parallelism degree as a launch flag, DeepSpeed selects the amount of state sharding with one field in a JSON file, and FSDP expresses the same choices in ordinary Python, adding tensor parallelism through a device mesh. It should add that all three can now express essentially the same configurations, so the remaining differences are mostly defaults, tooling and ecosystem fit.

</details>
