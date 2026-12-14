# Chapter 5 Worksheet: GPU Server and Rack Architecture

Use this worksheet after reading the chapter. Try every question and exercise before opening the answers at the end.

## Learning objectives

After completing this worksheet you should be able to:

1. Name the parts of a multi-GPU server and explain what each contributes to compute, data movement, or power and heat.
2. Distinguish DGX, HGX, MGX, and the NVL72, and map AMD's platform layers onto NVIDIA's.
3. Interpret a bidirectional bandwidth figure and explain why NVSwitch topology matters for tensor parallelism.
4. Explain how PCIe, NUMA placement, and GPUDirect affect the path between host memory, the network, storage, and GPU memory.
5. Follow one training step through a server and identify the three phases that set step time.
6. Build a rack power budget and explain three-phase power, kW against kVA, redundancy, and energy storage.
7. Trace heat through the two loops of a direct liquid cooling system and estimate coolant flow.

## Key terms

| Term | Definition |
|---|---|
| Rack-scale platform | A design in which the rack, not the individual server, is the unit that is engineered, shipped, and operated. |
| DGX | NVIDIA's complete, vertically integrated system with its own operating system image and validated software stack. |
| HGX | A board-level reference design carrying the GPUs and NVSwitch chips, which OEMs build servers around. |
| MGX | An open, modular reference architecture for how GPU, CPU, NIC, and storage modules fit standard chassis and racks. |
| NVLink | NVIDIA's dedicated GPU-to-GPU interconnect, separate from PCIe. |
| NVSwitch | A switch chip for NVLink that lets any GPU reach any other in one hop at full bandwidth. |
| Bidirectional bandwidth | A bandwidth figure that adds the send and receive directions together. |
| RDMA | Remote direct memory access: one machine reads or writes another machine's memory without involving either CPU. |
| NUMA | Non-Uniform Memory Access: memory attached to another CPU socket is slower to reach than local memory. |
| GPUDirect | A family of NVIDIA technologies that let GPUs exchange data with NICs and storage without passing through CPU memory. |
| Pinned memory | Host memory the operating system will not move, so a device can read it by DMA without an extra copy. |
| Checkpoint | A snapshot of model parameters and optimizer state sufficient to resume training. |
| Compute-to-communication ratio | How long the computation takes relative to synchronization; the main factor in how well a job scales across servers. |
| Power factor | The number between 0 and 1 that relates real power to apparent power: kW = kVA x PF. |
| N+1 redundancy | N units can carry the full load and one more is available as a spare. |
| Direct liquid cooling (DLC) | Coolant flows to cold plates mounted directly on the GPU and CPU packages and carries the heat out of the rack. |
| Coolant Distribution Unit (CDU) | The unit between the two cooling loops that exchanges heat, regulates flow, and keeps the loops separate. |
| Technology Cooling System (TCS) | The secondary loop on the IT side, from the CDU through rack manifolds and cold plates and back. |
| Facility Water System (FWS) | The primary loop from the facility's heat rejection equipment to the CDU and back. |
| Approach temperature | The temperature gap across the CDU heat exchanger between the two loops. |

## Check your understanding

1. What three jobs does the chapter say every part of a GPU server serves?
2. In one sentence each, what does a buyer get with DGX, HGX, and MGX?
3. What makes the NVL72 different from a server that goes into a rack?
4. A specification sheet lists 1.8 TB/s of NVLink bandwidth per GPU. How much can the GPU send at one time, and why?
5. Why did direct GPU-to-GPU NVLink wiring stop scaling, and how does NVSwitch fix it?
6. Why is the advice to keep each tensor-parallel group inside one NVLink domain?
7. On a dual-socket eight-GPU server, what goes wrong when a process driving a GPU on socket 0 reads data staged in socket 1's memory, and what is the remedy?
8. Without GPUDirect RDMA, what path does data take from a GPU to the network? What changes with it?
9. The chapter says PCIe is much slower than HBM, yet the batch copy in a training step is not usually a problem. Why?
10. Which three phases set the step time, and what bounds each one?
11. Why does the chapter say density follows power and cooling capacity, and not the other way around?
12. Name the five things a CDU does for a cluster operator.

## Worked exercises

### Exercise 1: Reading interconnect bandwidth

A Blackwell GPU has 18 NVLink links, each carrying 50 GB/s in each direction. A PCIe Gen5 x16 slot carries about 64 GB/s in each direction.

a. Compute the bidirectional bandwidth of one NVLink link and of all 18.
b. Compute the bidirectional PCIe Gen5 x16 figure and the ratio of NVLink to PCIe, counting both directions for each.
c. How long does a 4 MB input batch take to cross a Gen5 x16 link in one direction?

### Exercise 2: Cross-server gradient synchronization

A 70-billion-parameter model has BF16 gradients (2 bytes per parameter). Tensor parallelism splits it eight ways, each GPU has its own 400 Gb/s NIC (50 GB/s), and a ring all-reduce sends roughly twice the data size over the wire.

a. Compute the total gradient size and the share each GPU owns.
b. Compute the data each NIC sends and the pure transfer time per step.
c. How many parameters does each GPU hold after the eight-way split?
d. What must happen for this transfer not to stall the GPUs every step?

### Exercise 3: Rack power budget

An NVL72 rack has a DC load of about 120 kW. Power supplies convert AC to DC at roughly 90 to 94 percent efficiency.

a. Compute the AC power the facility must deliver at each end of the efficiency range.
b. Apply a 10 to 15 percent margin to the 120 kW load and compare with the chapter's planning range.
c. A traditional single-phase circuit is rated 20 to 30 amps at 208 V. How much power is that per circuit, and what does it imply for a 120 kW rack?
d. A UPS is rated 100 kVA at a power factor of 0.9. How many kW can it deliver?

### Exercise 4: Air cooling limits and coolant flow

a. Conventional room air is practical up to roughly 20 kW per rack, and containment can stretch that toward 30 kW. An air-cooled eight-GPU server draws up to about 10 kW. How many fit per rack in each case?
b. Using the design figure of about 1.5 litres per minute for each kilowatt cooled, estimate the flow for a 130 kW rack.
c. A liquid-cooled GPU of about one kilowatt takes roughly 1.5 litres per minute. How much coolant passes through its cold plate in a day, and is that water consumed?

### Exercise 5: Failure rate at cluster scale

Meta reported 466 job interruptions during a 54-day stretch of Llama 3 pre-training on up to 16,384 H100 GPUs, of which 419 were unplanned.

a. How many interruptions per day is that on average?
b. What share of the interruptions were unplanned?
c. What does this imply about checkpointing?

## Hands-on lab

This chapter prints no code and no commands, so the lab is a paper sizing exercise that uses only the chapter's figures and formulas. A spreadsheet or a sheet of paper is enough.

**Goal:** produce a one-page power and cooling plan for a small deployment of NVL72 racks, and a matching plan for air-cooled servers, then compare them.

**Part A: one NVL72 rack**

1. Write down the rack's contents: number of compute trays, GPUs and CPUs per tray, and NVSwitch trays. Confirm the GPU and CPU totals.
2. Start from the rack's DC load. Compute the AC power needed at 90 percent and at 94 percent supply efficiency.
3. Add the chapter's headroom range to the DC load and record the AC capacity you would plan per rack.
4. Compare that figure with what a single-phase 208 V circuit of 20 to 30 amps can deliver, and state why the rack needs three-phase feeds.
5. Assume your UPS is rated in kVA at a power factor of 0.9. Compute the kVA rating needed to carry the per-rack planning figure.
6. Compute the coolant flow for the rack using the per-kilowatt design figure.

**Part B: four racks**

7. Multiply the planning power and coolant flow by four.
8. List the redundancy you would ask for at each level (distribution, UPS, utility feed, CDU pumps), using the chapter's descriptions.
9. List the six liquid cooling parameters from the chapter's table and, for each, write the question you would put to the facility team.

**Part C: the air-cooled comparison**

10. For a room limited to 20 kW per rack, work out how many air-cooled eight-GPU servers of about 10 kW fit per rack, and how many racks are needed to reach 72 GPUs.
11. Write two or three sentences on what the comparison shows about density, and on what the air-cooled design loses in NVLink domain size.

Check your figures against the lab notes in the answers.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Compute (giving the GPUs work), data movement (feeding them fast enough to keep them busy), and power and heat (powering them and removing the heat they produce).
2. DGX: a complete, validated system with NVIDIA's operating system and direct NVIDIA support. HGX: a GPU baseboard reference design that an OEM builds a server around, choosing the CPUs, memory, NICs, storage, BMC, and chassis. MGX: a modular reference architecture that makes GPU, CPU, NIC, and storage modules interchangeable across standard chassis and racks.
3. It is the rack itself: a factory-integrated unit in which 72 GPUs share one NVSwitch fabric across the whole enclosure, so the unit of compute is the rack and any GPU can exchange data with any other at full NVLink speed without leaving the fabric.
4. 900 GB/s. The 1.8 TB/s figure is bidirectional, so it adds 900 GB/s sent and 900 GB/s received.
5. Each GPU has a fixed number of links, so as the GPU count grows each pair shares fewer links and some pairs need several hops through other GPUs. With NVSwitch every GPU connects its links to the switches, and any GPU reaches any other in one hop at full bandwidth.
6. Tensor parallelism splits a layer across GPUs, so partial results must be exchanged with a collective at every layer, and its speed sets the pace of the whole step. Inside an NVLink domain the collective is limited only by NVLink bandwidth; outside it, every layer would pay the cost of the slower network.
7. The request crosses the inter-socket link, which adds latency and lowers bandwidth, and for workloads that stage a lot of data through CPU memory the penalty can be significant. The remedy is to align the CPU process, its memory allocations, and its GPU to the same NUMA node, which most frameworks and schedulers support.
8. Without it, data is copied from the GPU into host memory, copied again into a buffer the NIC can read, and then sent. With GPUDirect RDMA the NIC reads directly from GPU memory over PCIe and the receiving NIC writes directly into the destination GPU's memory, which removes two copies and takes the CPU and system memory off the data path.
9. PCIe only carries input batches. Parameters, optimizer state, and activations stay in HBM across steps, and a batch copy is short enough to hide behind the previous step's compute, provided the data loader runs asynchronously.
10. Data loading, bounded by storage bandwidth and CPU throughput. GPU compute, bounded by HBM bandwidth or Tensor Core throughput. Cross-server gradient synchronization, bounded by network bandwidth and topology.
11. A rack can only hold as much equipment as the facility can power and cool. Air cooling tops out at roughly 20 to 30 kW per rack, so only a few 10 kW servers fit however much floor space is free, while direct liquid cooling sustains 100 kW or more and is what makes a 120 kW rack feasible.
12. Hydraulic isolation of the two loops, heat exchange from the TCS to the FWS, flow and pressure regulation as load changes, water quality control through filtration, and condensation prevention by keeping TCS temperatures above the dew point.

### Worked exercises

**Exercise 1**

a. One link: 50 + 50 = 100 GB/s. Eighteen links: 900 GB/s sent plus 900 GB/s received = 1.8 TB/s.
b. PCIe Gen5 x16: 64 + 64 = about 128 GB/s. Ratio: 1,800 / 128 = about 14.
c. 4 MB / 64 GB/s = about 60 microseconds.

**Exercise 2**

a. 70 billion x 2 bytes = about 140 GB. Per GPU: 140 / 8 = about 17.5 GB.
b. A ring all-reduce sends roughly twice the data: about 35 GB per NIC. At 50 GB/s that is about 0.7 seconds of pure transfer per step.
c. 70 billion / 8 = about 8.75 billion parameters.
d. The all-reduce has to overlap with the backward pass. If it does not, the GPUs wait about 0.7 seconds every step. More generally, when the synchronization is short next to the compute, adding servers helps in proportion; when it spills past the compute window, extra servers stop helping.

**Exercise 3**

a. 120 / 0.94 = about 127.7 kW and 120 / 0.90 = about 133.3 kW, which matches the chapter's range of approximately 127 to 133 kW.
b. 120 x 1.10 = 132 kW and 120 x 1.15 = 138 kW, which is consistent with the chapter's guidance to plan 130 to 140 kW of AC capacity per rack. Note that applying the margin on top of the AC figures from part a would give a higher range (about 140 to 153 kW); the chapter's planning range is the one to use for this worksheet.
c. 208 V x 20 A = about 4.2 kW and 208 V x 30 A = about 6.2 kW, so roughly 4 to 6 kW per circuit. A 120 kW rack would need 20 to 30 such circuits, which is not practical, so these racks are fed by several three-phase connections.
d. 100 kVA x 0.9 = 90 kW.

**Exercise 4**

a. Two servers at 20 kW per rack, three at 30 kW.
b. 130 x 1.5 = 195, so roughly 200 litres per minute.
c. 1.5 x 60 x 24 = 2,160 litres, about 2,000 litres a day. It is not consumed. The coolant circulates in a sealed loop and is cooled again, and the same charge can run for years. Water a facility actually consumes comes from evaporation at cooling towers and depends on facility design and climate.

**Exercise 5**

a. 466 / 54 = about 8.6 interruptions per day.
b. 419 / 466 = about 90 percent.
c. Failures at this scale are routine, so training must be able to resume from a recent checkpoint, and the checkpoint write should be asynchronous so it does not stall the GPUs.

### Hands-on lab notes

- Rack contents: 18 compute trays, each with two CPUs and four GPUs, plus nine NVSwitch trays. Totals: 72 GPUs and 36 CPUs.
- AC power for a 120 kW DC load: about 133 kW at 90 percent efficiency and about 128 kW at 94 percent.
- Planning capacity: 130 to 140 kW of AC per rack.
- Single-phase 208 V circuits deliver only about 4 to 6 kW each, so the rack needs several three-phase connections; the rack vendor's power document gives the exact number and ratings.
- UPS at power factor 0.9: 130 kW / 0.9 = about 144 kVA and 140 kW / 0.9 = about 156 kVA per rack.
- Coolant flow: about 1.5 litres per minute per kilowatt, so roughly 200 litres per minute for a 130 kW rack.
- Four racks: 520 to 560 kW of AC planning capacity and roughly 800 litres per minute.
- Redundancy: redundant PDUs for distribution failures, a UPS for utility transients and brief outages, dual utility feeds for a sustained failure of one feed, N+1 circuits so one spare is available, and N+1 pumps in the CDU.
- The six parameters: supply temperature, approach temperature, flow rate, pressure, water quality and filtration, and leak detection.
- Air-cooled comparison: two 10 kW eight-GPU servers per 20 kW rack is 16 GPUs per rack, so 72 GPUs need nine servers and five racks. Each server is its own eight-GPU NVLink domain, with the slower network between servers, where the NVL72 gives one 72-GPU domain. That limits how large a tensor-parallel group can be without paying network latency at every layer.

</details>
