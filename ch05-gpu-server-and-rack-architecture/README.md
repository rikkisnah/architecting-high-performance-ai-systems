# Chapter 5: GPU Server and Rack Architecture

## Summary

This chapter follows the hardware outward from one GPU to a server, a rack, and the facility that powers and cools it. It starts with the parts every multi-GPU server needs and the jobs they serve: compute, data movement, and power and heat. It then sorts out NVIDIA's DGX, HGX, and MGX families, introduces the NVL72 as a design where the rack is the node, and sets AMD's standards-led approach beside it. Two communication paths run through the chapter. GPU-to-GPU traffic uses NVLink and NVSwitch, and the chapter shows why tensor parallelism should stay inside one NVLink domain. CPU-to-GPU traffic uses PCIe, where NUMA alignment and GPUDirect decide whether the path becomes a bottleneck. A seven-step walk through one training step on an eight-GPU server ties the parts together and shows where step time is set. The second half opens an NVL72 rack, works through its power budget, three-phase delivery, redundancy, energy storage, and the move toward 800 VDC, and then traces heat through the two loops of a direct liquid cooling system.

## What you will learn

- The components of a multi-GPU server and which of the three jobs each one serves
- How DGX, HGX, MGX, and the NVL72 differ, and how AMD's platform layers map onto NVIDIA's
- How to read NVLink bandwidth figures and why NVSwitch topology matters for tensor-parallel training
- How PCIe, NUMA placement, and GPUDirect shape the path between the CPU, the network, storage, and GPU memory
- Where time goes in one training step, and why the compute-to-communication ratio governs scaling across servers
- How to build a rack power budget, including conversion efficiency, headroom, three-phase power, kW against kVA, and redundancy
- How heat moves from cold plates through the CDU to the facility, and which liquid cooling parameters must agree

## Code in this folder

This chapter has no code listings. It contains no scripts, shell commands, configuration, or queries, so this folder has no `code/` directory. The chapter's numeric content is covered by the worked exercises and the paper-based lab in the worksheet.

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| None | The chapter prints no code | Not applicable | Not applicable |

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab, and answers.
