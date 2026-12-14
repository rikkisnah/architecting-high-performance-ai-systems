# Chapter 1 Worksheet: Anatomy of AI Workloads

Use this worksheet after reading the chapter. Answers are at the end, hidden by default.

## Learning objectives

After working through this sheet you should be able to:

1. Explain how algorithm and hardware advances lined up to make the transformer the dominant architecture.
2. Distinguish generative from discriminative workloads by the shape of their compute cost.
3. Name the five stages of the transformer pipeline and identify where the resource demand sits.
4. Describe the attention and feed-forward sub-blocks of a layer and count the large matrix multiplications in each.
5. Explain how Mixture of Experts trades compute per token against memory and communication.
6. Break a training step into its four parts and estimate its cost relative to a forward pass.
7. Explain why prefill is compute-bound and decode is memory-bandwidth-bound, and which latency metric each one sets.
8. Compare training and inference on throughput, batch profile, memory, failure tolerance and communication.

## Key terms

| Term | Definition |
| --- | --- |
| Backpropagation | The method for training neural networks by propagating the loss backward to obtain a gradient for every weight. |
| CNN | An architecture that slides small learned filters across spatial data such as images. |
| RNN / LSTM | Architectures that process a sequence one step at a time while carrying a hidden state; LSTM adds mechanisms to keep that information over long sequences. |
| Transformer | An architecture that processes all sequence positions at once using self-attention and feed-forward layers. |
| GEMM | General matrix multiplication, the operation that makes up almost all of a transformer's compute. |
| Discriminative model | A model that maps an input to a fixed-size answer, such as a class or a score, in one forward pass. |
| Generative model | A model that produces new content, such as text one token at a time, so request cost varies with output length. |
| Token | The basic unit of a model's vocabulary, produced from text by a tokenizer. |
| Embedding | A table lookup that turns each token ID into a vector of the model's hidden dimension. |
| Hidden dimension (d) | The length of the vector that represents each token as it enters and leaves every layer. |
| Logits | The vocabulary-sized vector produced by unembedding, before softmax turns it into probabilities. |
| Self-attention | The sub-block in which each token builds context by weighing the other tokens in the sequence. |
| Multi-head attention | Attention split into h parallel heads, each working on a smaller dimension d/h. |
| Feed-forward network (FFN) | The sub-block that processes each token independently by projecting up to a larger dimension and back down. |
| Mixture of Experts (MoE) | A variant that replaces the single FFN with several expert FFNs and a router that sends each token to a subset. |
| Diffusion transformer (DiT) | A transformer used for iterative denoising of image or video patches. |
| Prefill | The inference phase that processes the whole prompt in parallel and produces the first output token. |
| Decode | The inference phase that generates one token at a time, reusing cached Key and Value vectors. |
| KV cache | The stored Key and Value vectors for every layer, written during prefill and reused during decode. |
| TTFT / TPOT | Time to first token (set by prefill) and time per output token (set by decode). |

## Check your understanding

1. (Recall) What did the 2009 GPU paper and the 2012 AlexNet result establish, and what hardware did AlexNet train on?
2. (Reasoning) CNNs scaled well on GPUs but RNNs did not. What property of RNN computation caused this?
3. (Recall) What two properties of a discriminative model's inference call make it easy to batch?
4. (Reasoning) Why does a system tuned for classification tend to perform poorly when it serves a generative model?
5. (Recall) List the five pipeline stages of a transformer-based language model in order.
6. (Reasoning) Which pipeline stages are minor from an infrastructure point of view, and which stage carries essentially all of the compute, memory and networking demand?
7. (Recall) What do the Query, Key and Value vectors each represent in the chapter's intuition for attention?
8. (Reasoning) Why does the attention score computation become a significant cost at very long sequence lengths when it is a small fraction at short ones?
9. (Reasoning) An MoE model stores more weights but spends less compute per token. Toward which resources does this shift the bottleneck, and why does communication enter the picture?
10. (Recall) Name the four parts of a single training step.
11. (Reasoning) Decode does far less arithmetic per step than prefill, yet it is limited by memory bandwidth. Explain why.
12. (Reasoning) Why is a GPU failure much more costly for a training run than for an inference service?

## Worked exercises

Each exercise reuses figures and formulas from the chapter.

### Exercise 1: Head dimension and FFN size

The chapter's small example model has hidden dimension d = 4,096, h = 32 attention heads, and an FFN intermediate dimension of 11,008.

a. What dimension does each attention head work on?
b. What is the ratio of the FFN intermediate dimension to d, and how does it compare with the ratios the chapter quotes for standard and modern designs?
c. The chapter gives the shape of the up-projection as [d x d_ff] and the down-projection as [d_ff x d]. How many weights are in each of these two matrices?

### Exercise 2: Counting matrix multiplications

The chapter says one transformer layer contains approximately six large matrix multiplications.

a. List them.
b. The same example model has 32 layers. Roughly how many large matrix multiplications does one pass through the layer stack involve?

### Exercise 3: Cost of a training step and of a generative request

a. Using the chapter's rule of thumb for the backward pass, express the cost of one training step as a multiple of one forward pass.
b. A discriminative request costs one forward pass. Using the chapter's approximation, how does the compute for a 500-token generated response compare with generating a single token?

### Exercise 4: Model state for a 70B-parameter model

Use the byte sizes the chapter gives: weights and gradients in BF16 at 2 bytes per parameter, and two Adam state tensors per parameter stored in FP32 at 4 bytes each.

a. How much memory do the weights occupy?
b. How much do the gradients occupy?
c. How much do the Adam optimizer states occupy?
d. How many times larger than the weights is the Adam state?

### Exercise 5: Cost of a failure

The chapter's example is an 8K GPU cluster at $15 per GPU-hour whose job must recover from a checkpoint taken 10 minutes earlier.

a. How many GPU-hours of work are lost?
b. What does that cost?

## Hands-on lab

This chapter has no code, so the lab is a paper or spreadsheet calculation built from the chapter's own rules.

**Goal:** build a small "training versus inference" sizing sheet for a model of your choice.

1. Pick a parameter count P (start with the chapter's 70B so you can check your sheet against Exercise 4).
2. Create cells for bytes per parameter for weights (2 for BF16), gradients (2 for BF16) and each Adam state tensor (4 for FP32, two tensors).
3. Compute weights, gradients and Adam state in GB, and the ratio of each to the weights.
4. Add an inference column that contains only the weights. Leave a labeled empty cell for the KV cache, and write one sentence on what makes it grow, using the chapter's description.
5. Add a failure-cost block: GPU count, price per GPU-hour, and minutes since the last checkpoint. Reproduce the chapter's $20,000 example, then halve the checkpoint interval and note the change.
6. Add a request-cost block: output tokens in, forward passes out, using the chapter's "one forward pass per generated token" approximation. Compare a 1-token, 50-token and 500-token response.
7. Write three sentences on what your sheet says about why training and inference clusters are built differently.

Do not expect your sheet to reproduce any measured system. It is a reasoning aid based on the chapter's rules of thumb.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. The 2009 paper showed that GPUs could speed up deep learning dramatically compared with multi-core CPUs. AlexNet, a deep CNN trained on two NVIDIA GTX 580 GPUs, won the ImageNet competition in 2012 by a large margin and marked the start of the deep learning era on GPU compute.
2. RNN computation is sequential: each step depends on the output of the previous step, so it cannot be spread across the time dimension. On a GPU with thousands of parallel cores most of the hardware sits idle at each step. CNN filters, by contrast, can be computed in parallel across spatial positions.
3. It performs a single forward pass and returns a fixed-size answer, so the cost of a call is predictable and bounded.
4. Generative requests have highly variable durations because cost grows with the number of tokens generated. Scheduling and batching that assume uniform request sizes break down when per-request compute varies widely, which makes load balancing and resource management much harder.
5. Tokenization, embedding, transformer layers, unembedding, sampling.
6. Tokenization, unembedding and sampling are computationally minor, and embedding is a memory lookup. The transformer layers account for essentially all of the demand for compute, memory and networking.
7. The Query expresses what the token is looking for, the Key expresses what information the token contains, and the Value is the content the token contributes.
8. The attention score matrix is s x s for a sequence of length s, so its cost grows with the square of the sequence length. The projections do not grow that way, so at very long lengths (the chapter mentions 32K, 128K and beyond) the score computation becomes significant or even dominant.
9. Toward memory capacity and communication. More weights must be stored even though each token activates only a fraction of them. When a large MoE model is sharded across GPUs, the router must dispatch tokens to the GPUs holding the chosen experts and gather the results back in order, which adds inter-GPU communication unlike that of a regular FFN.
10. Forward pass, loss computation, backward pass (backpropagation), optimizer step.
11. During decode only the new token's Query, Key and Value are computed, and the attention step becomes a vector-matrix operation, so the arithmetic is light. But the model must still load the full weight matrices and the KV cache from GPU memory for every output token. The time is therefore set by how fast memory can deliver data, not by peak FLOPS.
12. A training run is one long job: when a GPU fails, the job has to be recovered from the last checkpoint and restarted, so all the compute since that checkpoint is lost across the whole cluster. Inference serves many independent requests, so the affected requests can be re-routed to other GPUs at the cost of a brief latency spike.

### Worked exercises

**Exercise 1**

a. d / h = 4,096 / 32 = 128 dimensions per head.
b. 11,008 / 4,096 = 2.6875, which matches the "approximately 2.7 x d" the chapter gives for modern architectures and is below the standard 4 x d.
c. Each matrix has 4,096 x 11,008 = 45,088,768 weights, about 45 million.

**Exercise 2**

a. The Q, K and V projections and the attention output projection (four in attention), plus the FFN up-projection and down-projection (two in the FFN).
b. 6 x 32 = 192, so roughly two hundred large matrix multiplications.

**Exercise 3**

a. The backward pass costs about twice the forward pass, so a step costs about 1 + 2 = 3 times one forward pass.
b. Each generated token needs its own forward pass, so a 500-token response costs roughly 500 times the compute of generating 1 token.

**Exercise 4**

a. 70 x 10^9 x 2 bytes = 140 GB.
b. 70 x 10^9 x 2 bytes = 140 GB.
c. 2 tensors x 70 x 10^9 x 4 bytes = 560 GB.
d. 560 / 140 = 4 times the BF16 weights. (The chapter's statement that optimizer state needs twice the memory of the weights refers to the count of tensors; the factor of 4 here comes from also storing them at twice the byte width.)

Note: the chapter also quotes an approximate overall training footprint that is larger than the sum of these three items and does not itemize the remainder, so this exercise stops at the components.

**Exercise 5**

a. 8,000 GPUs x (10 / 60) hours = about 1,333 GPU-hours.
b. 1,333 x $15 = $20,000, which matches the chapter's figure.

### Hands-on lab

With P = 70B your sheet should show 140 GB of weights, 140 GB of gradients and 560 GB of Adam state for training, against 140 GB of weights for inference. The KV cache note should say that it grows linearly with the number of concurrent requests and their sequence lengths. The failure block should give $20,000 for 8,000 GPUs at $15 per GPU-hour and 10 minutes, and $10,000 for 5 minutes. The request block should give 1, 50 and 500 forward passes. Your three sentences should touch on memory footprint, the cost of failure, and variable per-request cost.

</details>
