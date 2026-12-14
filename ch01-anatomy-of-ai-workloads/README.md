# Chapter 1: Anatomy of AI Workloads

## Summary

This chapter sets up the question the rest of the book keeps returning to: what does a workload need from the hardware underneath it? It starts with a short history, from backpropagation through CNNs, RNNs and the arrival of GPU training, to show that each jump in capability came when an algorithm and the available hardware fitted each other. The transformer is the clearest case, because it removed the step-by-step dependency of recurrent models and is built almost entirely from large matrix multiplications that GPUs execute well.

The chapter then sorts workloads into generative and discriminative models, surveys the main architecture families (CNNs, RNNs, transformers, diffusion models), and walks through a transformer from tokenization to sampling. Inside each layer it separates self-attention from the feed-forward network and covers multi-head attention, Mixture of Experts and diffusion transformers. It closes by contrasting training with inference: the four parts of a training step, the prefill and decode phases of inference, and the differences in throughput, latency, memory, failure cost and communication that follow.

## What you will learn

- Why the history of neural networks is a history of matching algorithms to hardware, and why the transformer suits GPUs.
- How generative and discriminative workloads differ in per-request cost and what that means for batching and load balancing.
- The five stages of the transformer pipeline and which stage accounts for nearly all resource demand.
- What happens inside a transformer layer: attention, the feed-forward network, and the matrix multiplications behind both.
- How Mixture of Experts and diffusion transformers change (or do not change) the computational profile.
- The steps of a training step and the two phases of autoregressive inference, with the resource that limits each phase.
- The structural differences between training and inference infrastructure.

## Code in this folder

This chapter has no code listings, so there is no `code/` folder. The chapter is conceptual, and its numbers are worked through by hand in the worksheet.

| File | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| (none) | The chapter contains no scripts, commands or configuration files | Not applicable | Not applicable |

## Study worksheet

See [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a calculation lab and answers.
