# Chapter 2: Dissecting Workload Resource Utilization

## Summary

Chapter 1 described what AI workloads do. This chapter gives you the tools to work out what they cost. It defines four hardware resources that every workload draws on (compute, memory, communication and I/O, with memory split into capacity and bandwidth) and shows that they cannot be judged in isolation, which is why headline metrics such as MFU, TTFT and TPOT are composite signals.

The method is to decompose first and analyze second: break a workload into phases, classify each phase by its dominant resource, find which phases overlap, and read off the critical path. The Roofline model handles the compute versus memory-bandwidth question on one GPU, the Hockney model estimates communication time, and a simple volume over throughput comparison covers storage.

The chapter applies this to one training step of a 70B-parameter model (data loading, forward, backward, gradient synchronization, optimizer update, checkpointing) and to one inference request (tokenization, prefill, decode), with numbers at every stage. It ends by showing how the bottleneck moves with scale, context length, software optimization and model architecture.

## What you will learn

- The four resources, how each is measured, and why memory capacity and memory bandwidth are treated separately.
- How to read a Roofline plot: arithmetic intensity, the ridge point, and the compute-bound and memory-bound regimes.
- How to estimate communication time with the Hockney model and when latency or bandwidth dominates.
- How to decompose a training step into phases, estimate FLOPs, bytes and time for each, and find the critical path.
- How ZeRO sharding and activation checkpointing trade communication or compute for memory capacity.
- Why prefill sets TTFT and is compute-bound while decode sets TPOT and is memory-bandwidth-bound.
- How scale, long context, software optimizations and Mixture of Experts shift the bottleneck.

## Code in this folder

This chapter has no code listings, so there is no `code/` folder. Its content is formulas and worked numbers, which the worksheet turns into exercises and a calculation lab.

| File | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| (none) | The chapter contains no scripts, commands or configuration files | Not applicable | Not applicable |

## Study worksheet

See [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a calculation lab and answers.
