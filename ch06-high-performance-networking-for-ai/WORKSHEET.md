# Chapter 6 Worksheet: High-Performance Networking for AI

Chapter 6 comes in two parts, and this worksheet covers both: Chapter 6A (GPU communication and fabric topologies) and Chapter 6B (fabric technologies and diagnostics). Work through it after reading both. Answers are at the end, hidden by default.

## Learning objectives

After completing this worksheet you should be able to:

1. Compare TCP, RDMA, GPUDirect RDMA, GPU-initiated networking, and load-store access by who initiates a transfer, who moves the bytes, and how the remote memory appears.
2. Explain why load-store access is confined to a small lossless domain, and why that leads to separate scale-up and scale-out networks next to the front-end network.
3. Describe a network by bandwidth per GPU, reach, and oversubscription, and compute the reach and switch count of a fat-tree from its switch radix.
4. Tell planes, rails, and tiers apart and explain how they combine in a real scale-out design.
5. State how many bytes each collective moves per GPU, and convert a measured collective time into algorithm bandwidth and bus bandwidth.
6. Explain where each fabric technology handles loss, congestion, and load spreading: at the link, in the switch, or at the endpoint.
7. Apply the three-rung validation ladder and the top-down debugging order, and match common fault signatures to their counters.

## Key terms

| Term | Definition |
| --- | --- |
| Collective communication | An operation in which a whole group of GPUs contributes or receives data and which completes only when every participant's data has arrived. |
| All-reduce | A collective that combines every GPU's data and leaves every GPU with the full result. |
| RDMA | Remote direct memory access: the NIC segments, delivers, and places data directly into registered memory on the remote node, without the kernel or the remote CPU on the data path. |
| Queue pair (QP) | A send queue and a receive queue that together form one endpoint of an RDMA connection. |
| GPUDirect RDMA | Lets the NIC read and write GPU memory directly across PCIe, so RDMA data no longer passes through host memory. |
| GPU-initiated networking (IBGDA) | The GPU builds work requests and rings the NIC's doorbell itself, which removes the CPU proxy thread from the control path. |
| Load-store access | Reaching a peer GPU's memory with ordinary load and store instructions over a scale-up link, with no NIC, descriptor, or CPU involved. |
| Scale-up network | The short-reach, lossless fabric (for example NVLink) that carries loads and stores inside a tightly coupled group of GPUs. |
| Scale-out network | The RDMA network that connects GPUs across the cluster. |
| Oversubscription | The ratio between the bandwidth endpoints can offer to a part of the network and the bandwidth that part can carry onward. |
| Radix | The port count of a switch, which sets how many GPUs one switch can connect. |
| Plane | A slice of every GPU's bandwidth carried by its own switch or its own network; stacking planes restores full bandwidth. |
| Rail-optimized network | A design that wires NIC i of every server to the same switch or switch group (rail i), so GPUs at the same position are one hop apart. |
| Fat-tree (folded Clos) | A leaf-and-spine arrangement that is non-blocking when every switch has as much bandwidth going up as coming down. |
| PXN | An NCCL feature that first moves data over NVLink to the local GPU whose NIC is on the destination's rail. |
| Bus bandwidth | Algorithm bandwidth multiplied by a per-collective factor so that the result can be compared with link speeds. |
| In-network computing | Moving part of a collective's work, such as the additions in an all-reduce, from the GPUs into the switches. |
| ECMP | Equal-cost multipath: hashing each flow onto one of several equal-cost paths and keeping it there. |
| Packet spraying | Sending each packet of a flow over its own path and letting the receiving NIC place packets in memory in any order. |
| Priority flow control (PFC) | An Ethernet mechanism in which a switch with a filling queue sends a pause frame upstream for one traffic priority. |

## Check your understanding

1. The chapter asks three questions of every mechanism that moves a tensor between two GPUs. What are they?
2. A server has eight 800 Gb/s NICs, yet the classic TCP path is a poor way to move tensors between GPUs. If the wire is not the problem, what is?
3. Name the four RDMA building blocks the chapter describes and say what each one does.
4. GPUDirect RDMA and GPU-initiated networking each remove one intermediary from the RDMA path. Which intermediary does each remove?
5. Why can a fabric that carries loads and stores not behave like an ordinary data center packet network? Give the three practical requirements that follow.
6. In the output of `nvidia-smi topo -m`, what do PIX, NODE or SYS, and NV18 tell you? Which one do you want to see between a GPU and its NIC, and what does NCCL do by default otherwise?
7. Explain the difference between a rail and a plane. In which kind of design do the two coincide?
8. Ring-based all-reduce can tolerate an oversubscribed network, while all-to-all needs full bisection bandwidth. Why?
9. Every fabric has three jobs. Name them, and explain how all scale-up technologies handle the first one.
10. RoCE networks are made lossless. Why is that necessary, and what are the drawbacks of the standard tool used to do it?
11. How do Ultra Ethernet and MRC change where the work is done compared with InfiniBand and RoCE? What is the price MRC pays for keeping the verbs interface?
12. A running job has slowed down. What measurement tells you whether the network is the suspect, and what order of steps does the chapter give once it is?

## Worked exercises

### Exercise 1: Dividing a switch chip

A switch chip has a fixed total bandwidth of 51.2 Tb/s.

1. How many ports does it offer at 800 Gb/s, 400 Gb/s, 200 Gb/s, and 100 Gb/s?
2. A leaf switch has 32 ports facing GPUs and 32 facing the next tier. What is its oversubscription ratio?
3. The same switch is recabled with 48 GPU-facing ports and 16 uplinks. What is the ratio now, and what share of its link rate does each GPU get when every GPU sends across the tier at once?

### Exercise 2: Fat-tree reach, planes, and rails

With switch radix k, two non-blocking tiers connect k²/2 GPU ports and three tiers connect k³/4.

1. Compute the two-tier and three-tier reach for a 64-port switch.
2. The chapter's example network uses 51.2 Tb/s switches configured as 512 ports of 100 Gb/s. Compute the two-tier reach of one such network, and the number of leaf and spine switches it needs.
3. Each GPU has an 800 Gb/s NIC split into eight 100 Gb/s ports (eight planes), and each server has eight GPUs (eight rails). In scenario A (disjoint rails) every rail in every plane is its own network. In scenario B (connected rails) each plane is one network. For each scenario, how many independent networks are there, what is the largest cluster that fits in two tiers, and how many switches does that cluster need?
4. How many switches does scenario A need if it is built for only 131,072 GPUs? What does the comparison with scenario B tell you?
5. Without the eight-plane split, the switches would run as 64 ports of 800 Gb/s. What would the two-tier reach of scenario A and scenario B be?

### Exercise 3: How long does an all-reduce take?

A 70-billion-parameter model has BF16 gradients (2 bytes per parameter). An all-reduce makes each GPU send about twice the buffer and receive as much. A NIC carries about 100 GB/s in each direction and NVLink carries 900 GB/s in each direction.

1. How large is the gradient buffer, and how many bytes does each GPU send?
2. If every byte went through a single NIC, how long would the all-reduce take?
3. With the hierarchical algorithm on eight-GPU servers, only one-eighth of the gradients crosses each GPU's NIC. How many bytes is that per direction, and how long does it take?
4. How many bytes per direction remain for NVLink, and how long do they take?
5. The library pipelines these steps chunk by chunk. About how long does the whole all-reduce take, and which network sets the pace?

### Exercise 4: Bus bandwidth

The bus bandwidth factor is 2(N − 1)/N for all-reduce, (N − 1)/N for all-gather, reduce-scatter, and all-to-all, and 1 for broadcast and reduce. Algorithm bandwidth is S/t.

1. Compute the all-reduce factor and the all-gather factor for N = 8.
2. Suppose an all-reduce of a 140 GB buffer among the eight GPUs of one server takes 0.40 s. Compute the algorithm bandwidth and the bus bandwidth.
3. The chapter says an all-reduce inside one HGX B300 server should approach NVLink's per-direction bandwidth of 900 GB/s. Is the result in part 2 at that target? What time t would meet it exactly?
4. With in-network reduction, each GPU sends its buffer once and receives the result once (Chapter 6A). The bus bandwidth formula still applies the 2(N − 1)/N factor. What would you expect the reported bus bandwidth to do relative to the link rate?

### Exercise 5: Bandwidth and latency ratios

1. NVLink 5 gives each GPU 18 links of 400 Gb/s of usable bandwidth in each direction. Express the per-GPU total in Tb/s and in GB/s.
2. Per GPU and in one direction, the chapter's example cluster has 100 Gb/s of front-end bandwidth, 800 Gb/s of scale-out bandwidth, and the scale-up figure from part 1. Express scale-out as a fraction of scale-up, and front-end as a fraction of scale-out.
3. Light in fiber covers a kilometer in about 5 µs. Two GPUs are two kilometers apart. How long does a signal spend in the fiber in each direction, and how does that compare with the 3.6 µs that DeepSeek measured for a 64-byte RoCE transfer under one leaf?
4. DeepSeek measured 2.8 µs (InfiniBand) and 3.6 µs (RoCE) under one leaf, and 3.7 µs and 5.6 µs across a spine. How much latency did the climb to the spine add in each case?
5. DeepSeek-V3 dedicated 20 of the H800's 132 SMs to communication. What share of the GPU is that?

## Hands-on lab: is the network or the GPUDirect path the bottleneck?

This lab uses the files in [`code/`](code/). It follows the second rung of the chapter's validation ladder (RDMA between pairs) and the "GPUDirect RDMA silently disabled" failure signature. You need two servers with RDMA NICs, the `perftest` suite, and GPUs. Record your own measurements; no expected numbers are given here because they depend on your hardware.

1. **Check PCIe proximity.** On an NVIDIA node, run `nvidia-smi topo -m`. Compare the layout with [`code/nvidia-smi-topo-matrix.txt`](code/nvidia-smi-topo-matrix.txt). For every GPU, find its intended NIC and write down the entry between them (PIX, NODE, or SYS).
2. **Measure host-memory bandwidth.** Follow [`code/ib_write_bw-host-memory.sh`](code/ib_write_bw-host-memory.sh): start the receiver command on one server, then run the sender command on the other with the receiver's address in place of `<receiver>`. Note the reported bandwidth and the line rate of the NIC.
3. **Measure GPU-memory bandwidth.** Repeat with [`code/ib_write_bw-gpu-memory-cuda.sh`](code/ib_write_bw-gpu-memory-cuda.sh) on NVIDIA systems or [`code/ib_write_bw-gpu-memory-rocm.sh`](code/ib_write_bw-gpu-memory-rocm.sh) on AMD systems. Keep the NICs and all other settings the same. The device index is local to each server; if the NIC under test is paired with a different GPU, use that GPU's index.
4. **Interpret.** Fill in the table below and decide which of the chapter's cases you are in.

   | Run | Reported bandwidth | Line rate | Within a few percent of line rate? |
   | --- | --- | --- | --- |
   | Host memory | | | |
   | GPU memory | | | |

5. **If GPU memory falls well short while host memory is fine,** check the four usual causes the chapter lists, using the commands it names: `sudo lspci -vvv | grep ACSCtl` for the ACS setting of each PCIe bridge, the kernel log for the IOMMU, `lsmod` for the `nvidia-peermem` module (unless the system relies on the kernel's DMA-BUF support), and `nvidia-smi topo -m` for a GPU and NIC on opposite sides of the CPU.
6. **Look for run-to-run variation.** Repeat the same `ib_write_bw` test several times between the same two servers and write down each result. Decide whether the results are stable or jump between two levels.
7. **Optional.** Run a multi-GPU job with `NCCL_DEBUG=INFO` and look in the log for channels with the `GDRDMA` suffix. On NVIDIA NICs, read the transport counters under `/sys/class/infiniband/<device>/ports/<port>/hw_counters/` before and after a test.

Questions to answer in your lab notes:

- Which entry did you find between each GPU and its NIC, and is that what the chapter says you want?
- Did both runs reach within a few percent of line rate? If not, which component does the chapter's reasoning point to?
- Were repeated runs stable? If they split into a fast group and a slow group, which mechanism does the chapter blame, and which remedies does it list?

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Who initiates the transfer, who moves the bytes, and what the remote memory looks like to the initiator. For TCP the host initiates through a socket call, the kernel's TCP stack (or an offloading NIC) moves the bytes, and the remote memory is a byte stream the receiver must read. For RDMA an initiator (the CPU, or the GPU with GPUDirect Async) posts a description, the NIC moves the bytes, and the remote memory is a registered buffer named by an address and a key. For load-store the GPU's own threads initiate and move the bytes, and the remote memory is simply an address.
2. The path through the host. In classic TCP the tensor is copied across PCIe into host memory, copied again into socket buffers by the kernel, and read across PCIe a second time by the NIC, with the reverse on the receiver. Each byte crosses PCIe twice at each end and passes through host memory, costing CPU copies, protocol processing, system calls, and interrupts. Pushing 800 GB/s through host memory several times is beyond what the server's DRAM can sustain. TCP is also two-sided (send and recv) and the host still processes every packet.
3. Registration pins a buffer's pages, gives the NIC their address translations, and returns local and remote keys. A queue pair is a send queue plus a receive queue forming one endpoint of a connection; in the reliable connection transport the NIC guarantees reliable, in-order delivery. A work request describes the operation, buffer, and (for remote operations) the destination address and key; software then rings the NIC's doorbell to signal new work. A completion queue is where the NIC posts an entry when the transfer finishes, which software polls.
4. GPUDirect RDMA removes host memory from the data path: the NIC reads and writes GPU memory directly across PCIe, so data is no longer staged in pinned host buffers. GPU-initiated networking removes the CPU from the control path: the work queue and doorbell record move into GPU memory and a GPU thread posts the work request and rings the doorbell, so no CPU proxy thread is needed.
5. A load is a question the hardware expects to have answered; the instruction set has no way to say "ask again if no answer comes." The fabric must therefore act like an extension of the memory system and deliver every request with predictable latency and in order. In practice each link detects and repairs its own errors by retransmitting locally, switches never drop a request for lack of buffer space, and distances stay short. A data-center-scale packet network drops packets under congestion and recovers end to end, so it cannot make those promises.
6. PIX means the path crosses at most one PCIe switch. NODE or SYS means the traffic must cross the CPU's host bridges or the link between sockets. NV18 means two GPUs are joined by 18 NVLinks. You want PIX between each GPU and its NIC. With NODE or SYS, NCCL by default stages transfers through host memory instead of using GPUDirect RDMA.
7. A rail groups GPUs by position: NIC i of every server goes to rail i. A plane carries a slice of every GPU's bandwidth. They coincide when each rail is its own isolated network, as in rail-only designs.
8. In a ring, each GPU talks only to its neighbors, so if the ring order keeps most neighbor-to-neighbor traffic below the oversubscribed tier, little traffic crosses it. In a uniform all-to-all spread across many leaves, each GPU sends most of its data beyond its own leaf as many separate flows; if the upper tiers cannot carry that at the offered rate the exchange slows, and several senders converging on one receiver can cause incast.
9. Handling loss, controlling congestion, and spreading load across paths and planes. Scale-up technologies all handle loss at the link: credit-based flow control means a sender transmits only into buffer space the receiver has advertised, so congestion never forces a drop, and link-level retry resends a corrupted frame from the previous hop before any higher layer notices.
10. RoCE inherits the assumption that packets arrive in order and are almost never lost. Its NICs recover with go-back-N, so one drop forces the sender to repeat every packet after it, and a dropped acknowledgment can stall a connection until a timeout fires. PFC prevents drops but pauses an entire traffic class rather than the one offending flow; pauses propagate hop by hop, so congestion at one receiver can stall unrelated flows several switches away, and circular pauses can deadlock the network or cause pause storms.
11. They move the work to the endpoints. They tolerate loss, retransmit selectively, spray packets across paths from the NIC, and control congestion from the sender, while the switches mainly forward. MRC keeps the verbs interface by defining a new QP type, but an MRC connection supports only RDMA writes (with or without immediate data), with no reads, sends, or atomics.
12. Per-rank timing of each collective. If every rank arrives on time and the transfer itself is slow, the network is the suspect; if one rank arrives late every time, its GPU or host is (bisection narrows down which rank). Once the network is the suspect: rerun collective benchmarks on the job's own servers, bisect the set of servers until the shortfall attaches to one server or rail, test that server's NICs pair by pair, then read the counters on every link along the suspect path.

### Exercise 1

1. 51.2 Tb/s ÷ 800 Gb/s = 64 ports; ÷ 400 Gb/s = 128 ports; ÷ 200 Gb/s = 256 ports; ÷ 100 Gb/s = 512 ports.
2. 32 down and 32 up is 1:1, which is non-blocking.
3. 48 ÷ 16 = 3, so 3:1 oversubscribed. When every GPU sends across the tier at once, each gets one third of its link rate.

### Exercise 2

1. Two tiers: 64² ÷ 2 = 2,048 GPUs. Three tiers: 64³ ÷ 4 = 65,536 GPUs.
2. 512² ÷ 2 = 131,072 GPU ports. That takes 512 leaves (each with 256 ports down and 256 up) and 256 spines, 768 switches in all.
3. Scenario A: 8 rails × 8 planes = 64 independent networks. Each rail can hold 131,072 GPUs, so the cluster reaches 8 × 131,072 = 1,048,576 GPUs, using 64 × 768 = 49,152 switches. Scenario B: 8 networks (one per plane), each of which must fit all eight rails, so the cluster stops at 131,072 GPUs, using 8 × 768 = 6,144 switches.
4. At 131,072 GPUs each of scenario A's 64 networks carries 131,072 ÷ 8 = 16,384 GPUs and needs 64 leaves and 32 spines, 96 switches. 64 × 96 = 6,144 switches, the same as scenario B. Connecting the rails saves no hardware at this size; what differs is headroom (A stays at two tiers up to about a million GPUs), failure-domain size (1/64 versus 1/8 of the fabric per switch failure), and whether cross-rail traffic needs a scale-up hop.
5. A 64-port network reaches 2,048 GPUs in two tiers. Scenario A would have eight such networks, one per rail: 8 × 2,048 = 16,384 GPUs. Scenario B would be a single network: 2,048 GPUs. Eight planes multiply the radix by 8 and the two-tier reach by 64.

### Exercise 3

1. 70 billion × 2 bytes = 140 GB. Each GPU sends about 2 × 140 = 280 GB and receives as much.
2. 280 GB ÷ 100 GB/s = 2.8 s.
3. 280 GB ÷ 8 = 35 GB in each direction; 35 ÷ 100 = 0.35 s.
4. 280 − 35 = 245 GB in each direction; 245 ÷ 900 ≈ 0.27 s.
5. About as long as the slowest leg, roughly 0.35 s, set by the scale-out network.

### Exercise 4

1. All-reduce: 2 × 7 ÷ 8 = 1.75. All-gather: 7 ÷ 8 = 0.875.
2. Algorithm bandwidth = 140 ÷ 0.40 = 350 GB/s. Bus bandwidth = 350 × 1.75 = 612.5 GB/s.
3. No. 612.5 GB/s is well below 900 GB/s, which points to a problem to investigate. To reach 900 GB/s of bus bandwidth, the algorithm bandwidth must be 900 ÷ 1.75 ≈ 514 GB/s, so t ≈ 140 ÷ 514 ≈ 0.27 s.
4. It can exceed the link rate and approach about twice it. Each GPU's traffic roughly halves, while the formula still assumes the full factor. This follows from the chapter's description; the chapter does not state it.

### Exercise 5

1. 18 × 400 Gb/s = 7,200 Gb/s = 7.2 Tb/s. Each link is 50 GB/s, so 18 × 50 = 900 GB/s.
2. 800 ÷ 7,200 = one ninth. 100 ÷ 800 = one eighth.
3. 2 km × 5 µs/km = 10 µs in each direction, roughly three times the 3.6 µs same-leaf RoCE latency (10 ÷ 3.6 ≈ 2.8).
4. InfiniBand: 3.7 − 2.8 = 0.9 µs. RoCE: 5.6 − 3.6 = 2.0 µs.
5. 20 ÷ 132 ≈ 15%.

### Hands-on lab

Your numbers will differ, so check your reasoning against the chapter:

- You want PIX between each GPU and its NIC. NODE or SYS means the path crosses the CPU's host bridges or the link between sockets, and NCCL will by default stage through host memory.
- A healthy pair reaches within a few percent of line rate from both host memory and GPU memory. If host memory reaches line rate but GPU memory falls well short, the network is fine and the problem lies in the PCIe path between GPU and NIC. The usual causes are PCIe Access Control Services enabled on the switch between GPU and NIC, an IOMMU configuration that blocks or slows peer-to-peer transfers, a missing peer-memory driver, or a GPU paired with a NIC on the far side of the CPU. In the `lspci` output, a line containing `SrcValid+` means ACS may be enabled. In an NCCL log, the matching sign is the absence of `GDRDMA` channels.
- Results that jump between two levels point to ECMP hash collisions: a few large flows hashed onto the same link. The leaf switches' uplink counters then show some uplinks near line rate while others sit nearly idle. The remedies the chapter lists are adaptive routing or flowlet switching in the switches, more queue pairs per connection to add entropy for the hash, and packet spraying by the NIC.

</details>
