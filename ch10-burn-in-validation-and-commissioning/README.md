# Chapter 10: Burn-in, Validation, and Commissioning

## Summary

A cluster that powers on is not yet a cluster that works. New hardware fails most often early in its life, and in an AI cluster two things make that worse: scale turns a rare per-part defect into a near certainty, and the tight coupling of a training job means one weak GPU, cable, or switch slows or stops everything. This chapter explains how to find those problems before users do.

It lays out a burn-in campaign that first freezes the configuration and then tests in layers, from a single node to the links inside it, to node pairs, to the whole cluster, and finally to a multi-day soak with a real workload. It shows how to check nodes with DCGM on NVIDIA and with RVS and AGFHC on AMD, how to check link health before measuring bandwidth, how to read NCCL test results, and how to locate a slow node by bisection. It then covers baselines as distributions, acceptance criteria written in advance, rules for retries, quarantine, and exceptions, six commissioning gates from delivery to handoff, what changes for rack-scale systems, and how teams automate the loop. Sample outputs in the chapter are illustrative, not measured.

## What you will learn

- Explain why early failures, scale, and coupling make burn-in essential for AI clusters
- Plan a campaign that freezes configuration, tests from the inside out, and defines stop conditions in advance
- Run and read vendor diagnostics, treating a skip as a setup failure and reading the reason behind a verdict
- Check link health and measure RDMA and collective bandwidth, including the difference between algbw and busbw
- Isolate a slow node or link with pair tests and bisection
- Turn measurements into baselines and acceptance criteria kept per configuration, scale, and version
- Walk the six commissioning gates and describe the orchestrator loop that automates them

## Code in this folder

All files are in [`code/`](code/). The chapter has 25 listings: 11 sets of commands, 2 JSON records, and 12 samples of output. Each one is saved exactly as the chapter prints it. Shell and text files start with a header comment naming the section they come from. The two JSON files have no header, because JSON has no comment syntax.

None of the command files is a ready-made automation script. They are the commands the chapter shows, grouped as the chapter groups them, and several mix commands meant for different machines or vendors. Read the header of each file, then run the lines you need one at a time. All of them need GPU cluster hardware.

### Commands

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `code/golden_settings_snapshot.sh` | Recording what a node is (GPU identity, firmware, PCIe, link state, topology) for the golden settings check | Fragment: run the NVIDIA half or the AMD half, line by line | `nvidia-smi` and `ibstat`, or `amd-smi` and `rocm-smi` |
| `code/dcgm_diag_invocations.sh` | DCGM Level 3 diagnostics with JSON output, a retest of selected GPUs, a longer stress, and a plain compute stress | Fragment: pick one command | DCGM (`dcgmi`), NVIDIA GPUs; `gpu_burn` built in the current directory |
| `code/watch_gpu_telemetry.sh` | Watching temperature, clock, power, and throttle reasons every five seconds during stress | Run the command; stop with Ctrl-C | `nvidia-smi` |
| `code/xid_and_memory_state.sh` | Finding which GPU logged an Xid, then reading ECC counters and row remapping state | Run line by line | `nvidia-smi`, rights to read the kernel log |
| `code/amd_node_checks.sh` | Idle sanity read, GPU stress, and error readings on an AMD Instinct node | Run line by line; take the error readings before and after the stress | `amd-smi`, ROCm Validation Suite (`rvs`) |
| `code/inside_the_box_checks.sh` | Measuring NVLink bandwidth inside one node and proving that the run did not touch the network | Fragment: run line by line | `nvbandwidth`, `nccl-tests` built under `./build`, `mpirun`, `nvidia-smi` |
| `code/link_health_checks.sh` | Mapping RDMA devices, then reading the physical layer, FEC histogram, and NIC PCIe link | Run line by line on both ends of each link | ConnectX NICs, `mlxlink`, `ibdev2netdev`, `rdma` |
| `code/pairwise_rdma_and_two_node_allreduce.sh` | Pairwise RDMA bandwidth, the same from GPU memory, and a two-node all-reduce | Fragment: the server line and the client lines run on different nodes | `perftest` (`ib_write_bw`), `nccl-tests`, `mpirun`, two nodes |
| `code/rack_scale_fabric_checks.sh` | Verifying the NVLink fabric and the IMEX domain on a rack-scale system | Fragment: some lines run on compute hosts, some on the leader switch tray, one only on HGX hosts | A GB200 or GB300 NVL72 rack, or an HGX host for the fabric manager check |
| `code/gate3_ten_commands.sh` | The ten-command minimum for every new NVIDIA node at Gate 3 | Run line by line; command 6 writes `diag.json` | `nvidia-smi`, `dcgmi`, `nvbandwidth`, `ibstat`, `mlxlink`, `nccl-tests`, `mpirun` |
| `code/gate5_storage_checks.sh` | Front-end throughput and a checkpoint-shaped write and read back at Gate 5 | Run line by line from a GPU node, with your own storage target and mount | `iperf3`, `fio` |

### Records

| File | What it shows | How to use it | Requirements |
|---|---|---|---|
| `code/phase3_pair_record.json` | What one phase 3 pair test might store as evidence. Illustrative, and the field names are yours to choose | Read it, or load it with any JSON tool; the worksheet lab uses it | None (Python 3 for the lab) |
| `code/dcgm_diag_record.json` | An abridged, illustrative `dcgmi diag -j` record with two tests for one eight-GPU node | Read it, or load it with any JSON tool; the worksheet lab uses it | None (Python 3 for the lab) |

### Sample output

These files in `code/sample-output/` hold the output samples the chapter prints. They are illustrative: the layout follows the tools' documentation and the values are representative, not measured on a particular cluster. Your own first clean runs, not these numbers, become your baseline. They cannot be run.

| File | What it shows |
|---|---|
| `golden_check_output.txt` | A golden settings comparison on a healthy node and on a drifted node (`golden_check` stands for a script of your own) |
| `leaf_switch_snapshot.txt` | Health readings and before-and-after port counters for one leaf switch |
| `ecc_before_after.txt` | Corrected memory error counters for two GPUs before and after a stress run |
| `dcgm_three_rules.txt` | How a skip, a failure with a reason, and a repeated failure look in a report |
| `watch_gpu_telemetry_output.txt` | Telemetry lines showing a power cap on two GPUs and a hardware thermal slowdown on a third |
| `xid_and_memory_state_output.txt` | An Xid 63 line and the matching row remapping state |
| `amd_node_checks_output.txt` | An idle AMD GPU and its ECC counters |
| `inside_the_box_output.txt` | NCCL transport lines and an unchanged NIC counter |
| `mlxlink_healthy_output.txt` | The first lines of a healthy `mlxlink` report |
| `ib_write_bw_output.txt` | The summary line of a pairwise RDMA test |
| `all_reduce_perf_output.txt` | Four rows of a two-node all-reduce sweep |
| `nvidia_imex_ctl_output.txt` | The answer of a healthy local IMEX daemon |

The chapter also names many commands inline, without a listing (for example the AMD equivalents of the Gate 3 commands). Those are not saved as files.

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for key terms, questions, worked exercises, a hands-on lab, and answers.
