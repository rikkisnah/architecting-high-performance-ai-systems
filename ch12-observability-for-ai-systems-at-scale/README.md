# Chapter 12: Observability for AI Systems at Scale

## Summary

A cluster that passed acceptance on day one drifts as it ages. Parts wear, cooling degrades, and the usual result is not a crash but a job that quietly gets slower. This chapter shows how to notice that drift and trace it to a cause. It follows one illustrative incident: a training job on 64 servers whose step time slips by 9 percent with no alarm and no error.

The chapter treats the cluster as six layers of evidence, from the job's own step time down to rack power and cooling, and explains the roles of metrics, logs, events, and traces. It covers how to collect telemetry from DCGM, the kernel log, the BMC, and the scheduler, how to label every record with the same identity so the sources can be joined, and how often to sample each signal. A four-move method then walks from symptom to cause. Further sections explain how to read Xid events, ECC errors and row remapping, and NVLink and PCIe counters, and how to turn all of it into automated health gates, a node state loop, alerts that demand action, and short runbooks.

## What you will learn

- Describe the layers a slow step can come from, and the four kinds of data that fill them
- Build a telemetry pipeline whose records share one set of identity labels
- Choose sampling intervals by how fast each signal moves
- Follow a symptom to its cause with four moves: baseline, resource, scope, one layer down
- Read Xid events through the vendor catalog and size the response by blast radius
- Interpret ECC counts, row remapping, and NVLink and PCIe counters as changes, not totals
- Design pre-job, in-job, and post-job gates, node states, alerts, and runbooks that close the loop

## Code in this folder

All files are in [`code/`](code/). Each listing is kept exactly as the chapter prints it, with a header comment added that names the section it comes from. All of them need a node with NVIDIA GPUs or a monitoring stack, so none can be tried on a laptop.

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `code/gpu_clocks_and_slowdown_reasons.sh` | Clocks, temperature, and power for every GPU, then the reasons a GPU gave for slowing down | Run the two commands on a GPU node | NVIDIA GPUs and driver (`nvidia-smi`) |
| `code/sm_clock_below_fleet_median.promql` | A peer comparison: any GPU whose SM clock is more than 10 percent below the fleet median | Fragment, not a complete rule file: paste the expression into the Prometheus expression browser, or use it as the `expr` of an alerting rule | Prometheus scraping DCGM Exporter |
| `code/find_xid_events.sh` | Finding Xid events in the kernel log, with the preceding line for context | Run the command on a GPU node | Linux, NVIDIA driver, rights to read the kernel log |
| `code/preflight_capture.sh` | The artifacts a pre-job gate should capture: full GPU state, topology, a short DCGM diagnostic, and recent Xid events | `bash preflight_capture.sh` on a GPU node; it writes four `preflight-*.txt` files into the current directory | NVIDIA GPUs and driver, DCGM (`dcgmi`), `journalctl` |

Notes:

- `preflight_capture.sh` is a sketch, as the chapter says. It captures evidence but makes no decision. A real gate parses the output, ties it to the GPU UUID, and changes the node's state in the scheduler.
- The chapter names many more commands inline, without a listing, for example `nvidia-smi nvlink -s`, `nvidia-smi topo -m`, `nvidia-smi -q -d PCIE`, `lspci -vv`, `amd-smi metric -e`, `amd-smi bad-pages`, and `amd-smi metric -v`. They are not saved as files; see the tables in the chapter for when to use each.
- No program output is included here, because these commands only produce meaningful output on GPU hardware.

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for key terms, questions, worked exercises, a hands-on lab, and answers.
