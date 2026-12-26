# Architecting High-Performance AI Systems with GPU and CUDA

Companion repository for the book *Architecting High-Performance AI Systems with GPU and CUDA* (Packt).

The book is for infrastructure and platform engineers who design, build, and run GPU clusters for AI: GPU servers and racks, high-performance networking, storage, distributed training and inference, burn-in, scheduling, observability, and cost.

This repository holds, for every chapter:

- a short summary of what the chapter covers
- the code and configuration shown in the chapter
- a study worksheet with key terms, questions, worked exercises, a hands-on lab, and answers

## Chapters

### Part 1: Foundations: AI workloads and the GPU compute stack

| Chapter | Title | Folder |
|---|---|---|
| 1 | Anatomy of AI Workloads | [ch01-anatomy-of-ai-workloads](ch01-anatomy-of-ai-workloads/) |
| 2 | Dissecting Workload Resource Utilization | [ch02-dissecting-workload-resource-utilization](ch02-dissecting-workload-resource-utilization/) |
| 3 | GPU Architecture Through a Systems Lens | [ch03-gpu-architecture-through-a-systems-lens](ch03-gpu-architecture-through-a-systems-lens/) |
| 4 | GPU Computing Libraries: CUDA and ROCm | [ch04-gpu-computing-libraries-cuda-and-rocm](ch04-gpu-computing-libraries-cuda-and-rocm/) |

### Part 2: Infrastructure: designing and building GPU clusters

| Chapter | Title | Folder |
|---|---|---|
| 5 | GPU Server and Rack Architecture | [ch05-gpu-server-and-rack-architecture](ch05-gpu-server-and-rack-architecture/) |
| 6A | GPU Communication and AI Fabric Topologies | [ch06-high-performance-networking-for-ai](ch06-high-performance-networking-for-ai/) |
| 6B | AI Fabric Technologies and Diagnostics | [ch06-high-performance-networking-for-ai](ch06-high-performance-networking-for-ai/) |
| 7 | Storage and Data Pipeline Architecture | [ch07-storage-and-data-pipeline-architecture](ch07-storage-and-data-pipeline-architecture/) |
| 8 | Distributed Training at Scale | [ch08-distributed-training-at-scale](ch08-distributed-training-at-scale/) |
| 9 | AI Inference at Scale | [ch09-ai-inference-at-scale](ch09-ai-inference-at-scale/) |

### Part 3: Operations: running AI infrastructure at scale

| Chapter | Title | Folder |
|---|---|---|
| 10 | Burn-in, Validation, and Commissioning | [ch10-burn-in-validation-and-commissioning](ch10-burn-in-validation-and-commissioning/) |
| 11A | Cluster Orchestration with Slurm and Kubernetes | [ch11-cluster-orchestration-and-job-scheduling](ch11-cluster-orchestration-and-job-scheduling/) |
| 11B | Job Scheduling: Placement, Fair Share, and Preemption | [ch11-cluster-orchestration-and-job-scheduling](ch11-cluster-orchestration-and-job-scheduling/) |
| 12 | Observability for AI Systems at Scale | [ch12-observability-for-ai-systems-at-scale](ch12-observability-for-ai-systems-at-scale/) |
| 13 | Scaling, Cost Optimization, and the Road Ahead | [ch13-scaling-cost-optimization-and-the-road-ahead](ch13-scaling-cost-optimization-and-the-road-ahead/) |

Two chapters come in two parts. Chapters 6A and 6B (High-Performance Networking for AI) share the `ch06` folder, and Chapters 11A and 11B (Cluster Orchestration and Job Scheduling) share the `ch11` folder. Each of those folders has one `README.md` and one `WORKSHEET.md` that cover both parts and say which part each file or question belongs to.

## How each chapter folder is laid out

```text
chNN-chapter-title/
├── README.md      summary, what you will learn, index of the code
├── WORKSHEET.md   study worksheet with answers
└── code/          code and configuration from the chapter
```

A chapter without code listings has no `code/` folder; its `README.md` says so.

Where the book points to a chapter's folder by its short name (for example, the `ch04` folder), the files are in that chapter's `code/` folder here, such as `ch04-gpu-computing-libraries-cuda-and-rocm/code/`.

## Using the code

Each chapter's `README.md` lists what every file needs to run. Some listings are fragments of a larger configuration and are marked as such. Many examples need an NVIDIA or AMD GPU and the matching driver stack; the chapter text says which.

Where a folder includes captured output, it is the output from the authors' own run, on the hardware named in that chapter's `README.md`. Your numbers will differ on other hardware.

## Using the worksheets

Read the chapter first, then work through `WORKSHEET.md` without looking at the answers. The answers are collapsed at the end of each worksheet.

## Status

The book is in technical review. The contents of this repository follow the manuscript and will change until publication.

This is an early version shared for feedback:

- The summaries and worksheets were drafted with AI assistance from the manuscript and are still being checked by the authors.
- The Chapter 6 and Chapter 11 folders follow the split chapters (6A and 6B, 11A and 11B). Their worksheets were checked against the split text in December 2026.
- Listings that need a GPU, a cluster, Slurm, or Kubernetes are reproduced as they appear in the chapters. Each chapter's `README.md` says which files have been run and which are fragments.

If you find a mistake, please open an issue.

## License

The code in this repository is released under the Apache License 2.0. See [LICENSE](LICENSE).
