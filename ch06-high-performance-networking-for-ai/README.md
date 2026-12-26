# Chapter 6: High-Performance Networking for AI

Chapter 6 comes in two parts, and this folder covers both:

- **Chapter 6A: GPU Communication and AI Fabric Topologies** (theory and examples)
- **Chapter 6B: AI Fabric Technologies and Diagnostics** (technologies and troubleshooting)

## Summary

Once a model is spread over many GPUs, every GPU depends on data held by its peers, and most of that data moves in collective operations that finish only when the slowest participant finishes. Chapter 6A follows that data. It compares three ways one GPU can reach another GPU's memory (TCP sockets, RDMA through a NIC, and direct load-store access), and shows why they lead to three separate networks: front-end, scale-out, and scale-up. It then describes those networks by bandwidth, reach, and oversubscription, surveys the topologies used to wire them (mesh, switched planes, rails, fat-trees, torus, dragonfly), and looks at how collectives are split across the scale-up and scale-out networks, how their speed is measured, and how switches can do part of the arithmetic.

Chapter 6B turns from shape to behavior. It explains how scale-up and scale-out fabric technologies handle loss, congestion, and load spreading, and which of them let switches perform reductions (SHARP, NVLS, UALink 2.0, and Ultra Ethernet 1.1). It then gives a method for keeping a fabric fast: validate it from the bottom up before use, and debug it from the top down when a job slows.

## What you will learn

- How TCP, RDMA, GPUDirect RDMA, GPU-initiated networking, and load-store access differ in who starts a transfer, who moves the bytes, and how remote memory appears.
- Why AI clusters build separate front-end, scale-out, and scale-up networks, and how each trades bandwidth, reach, and oversubscription.
- How planes, rails, and tiers combine, and how to compute the reach and switch count of a fat-tree from the switch radix.
- What each collective puts on the wire, how hierarchical algorithms and PXN keep traffic on rails, and how to read bus bandwidth.
- How NVLink, UALink, scale-up Ethernet, InfiniBand, RoCE, Ultra Ethernet, and MRC each handle loss, congestion, and load spreading, and where in-network computing fits.
- How to validate a fabric in three rungs (links, RDMA pairs, collectives) and how to trace a slow job back to a link, a setting, or a slow rank.
- Which counters and benchmark patterns identify the most common network faults.

## Code in this folder

The two chapters are mostly conceptual. Its listings are one example of command output in Chapter 6A and three pairs of benchmark commands in Chapter 6B. Commands that the chapters mention only inside a sentence (for example `sudo lspci -vvv | grep ACSCtl`, `lsmod`, or `NCCL_DEBUG=INFO`) are used in the worksheet lab but are not saved as files.

| File | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| [`code/nvidia-smi-topo-matrix.txt`](code/nvidia-smi-topo-matrix.txt) | Chapter 6A. The example device matrix the chapter shows for `nvidia-smi topo -m`, used to explain PIX, NODE, and NV18. Reference output, not a script. | Run `nvidia-smi topo -m` on your own node and compare the layout | A node with NVIDIA GPUs and the NVIDIA driver |
| [`code/ib_write_bw-host-memory.sh`](code/ib_write_bw-host-memory.sh) | Chapter 6B. RDMA write bandwidth between two NICs with test buffers in host memory. Two commands for two machines, so it cannot run as one script. | Run the first command on the receiving server, then the second on the sending server, replacing `<receiver>` | Two servers with RDMA NICs, the `perftest` suite, device name `mlx5_0` as in the chapter |
| [`code/ib_write_bw-gpu-memory-cuda.sh`](code/ib_write_bw-gpu-memory-cuda.sh) | Chapter 6B. The same test with buffers in GPU memory on NVIDIA systems. Two commands for two machines. | Same as above | As above, plus NVIDIA GPUs and a `perftest` build that accepts `--use_cuda` |
| [`code/ib_write_bw-gpu-memory-rocm.sh`](code/ib_write_bw-gpu-memory-rocm.sh) | Chapter 6B. The same test with buffers in GPU memory on AMD systems. Two commands for two machines. | Same as above | As above, plus AMD GPUs and a `perftest` build that accepts `--use_rocm` |

The code is kept exactly as the chapter prints it, including the `<receiver>` placeholder.

## Study worksheet

See [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab, and answers.
