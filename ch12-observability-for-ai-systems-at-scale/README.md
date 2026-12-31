# Chapter 12: Observability for AI Systems at Scale

## Summary

A cluster that passed acceptance on day one drifts as it ages. A fan slows down, a memory cell wears, a cable loosens. This chapter shows how to collect enough data about the running system to find out why a job got slower or died. It follows two illustrative stories on the same training job, which runs on 64 servers with eight GPUs each. In the first, the step time slips by 9 percent with no crash and no alarm, and the trail leads to a failed fan in one server. In the second, the job dies at 3 a.m., all 64 servers report that they lost contact with their peers, and the trail leads to the first event: a link that went down on one switch port.

The chapter has eight sections. "The six layers of evidence" maps where a problem can hide, from the job's step time down to rack power and cooling. "Collecting telemetry you can trust" builds the pipeline: sources, shared identity labels, an asset table, and sampling intervals. "Following a symptom down to its cause" solves the first story with four moves. "Reading GPU errors, memory, and links" covers Xid events, AMD error records, ECC errors and row remapping, and link counters. "Following a crash to its first event" solves the second story with four steps. "Letting health checks run themselves" covers the node state loop and passive and active checks. "Writing alerts and runbooks that people and AI agents can use" covers alerts, dashboards, and runbooks. "Watching the fleet over months" covers fleet data and the annualized failure rate.

## What you will learn

- Collect and label GPU cluster telemetry
- Trace a slow or crashed job to its cause
- Read GPU error and memory reports from NVIDIA and AMD hardware
- Automate health checks that change what the scheduler does
- Write alerts and runbooks that both people and AI agents can act on

## Code in this folder

All files are in [`code/`](code/). They are the longer listings from the chapter, with the files that the chapter refers to but prints only in part. [`code/README.md`](code/README.md) lists them by chapter section.

Two of the files can be tried on a laptop: the Python scripts `merge_timeline.py` and `afr.py`, with the sample logs and the sample CSV. They use only the Python standard library. Everything else needs a node with NVIDIA GPUs or a monitoring stack. The two shell scripts were checked for syntax only, and the Prometheus and Alertmanager files were not loaded into a live system.

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| [`code/asset-table.csv`](code/asset-table.csv) | Four sample rows of the asset table: two GPUs of `node-17` and two of `node-43`, each with its UUID, PCI address, serial number, NIC, switch port, rack, and install date | Data file. Search it as the chapter does: `grep "^node-43,1," asset-table.csv` | None |
| [`code/refresh_asset_table.sh`](code/refresh_asset_table.sh) | Prints this node's asset table rows. The GPU columns come from `nvidia-smi`, and the NIC, switch port, rack, and install date come from an inventory file | `bash refresh_asset_table.sh /path/to/inventory.csv` on a GPU node. The inventory file has one line per GPU: `node,gpu_index,nic,switch_port,rack,installed` | NVIDIA GPUs and driver (`nvidia-smi`), an inventory file |
| [`code/prometheus/gpu-nodes-targets.yaml`](code/prometheus/gpu-nodes-targets.yaml) | A Prometheus target file that adds rack and zone labels to every metric from `node-17` | Install under `/etc/prometheus/targets/` and name it in a `file_sd_configs` entry of the scrape job. Generate it from your inventory | Prometheus, DCGM Exporter on port 9400 |
| [`code/gpu-memory-policy.yaml`](code/gpu-memory-policy.yaml) | The memory error policy in three blocks: return to vendor, quarantine and diagnose, warn and watch | Not runnable. It is a policy written as configuration, to read and adapt | None |
| [`code/merge_timeline.py`](code/merge_timeline.py) | Merges log files from several sources into one timeline, earliest event first | `python3 merge_timeline.py NAME=FILE [NAME=FILE ...]` (see the first example after this table) | Python 3.9 or later |
| [`code/sample-logs/`](code/sample-logs/) | The four log files of the crash story: `leaf-07.log`, `kernel-node-43.log`, `rank-337.log`, and `rank-0.log`, one line each | Input for `merge_timeline.py` | None |
| [`code/preflight_check.sh`](code/preflight_check.sh) | A pre-job check that returns a decision. It checks the GPU count against the asset table, the row remapping state, recent Xid events, and a level 1 DCGM diagnostic. It prints one line of JSON and exits non-zero to quarantine | Run on a GPU node, usually from the Slurm prolog. Set `ASSET_TABLE` to the path of the asset table (default `/etc/cluster/asset-table.csv`) and `CLEAN_SINCE` to when the node was last known clean (default `-30 min`) | NVIDIA GPUs and driver, DCGM (`dcgmi`), `journalctl` |
| [`code/prometheus/gpu-rules.yaml`](code/prometheus/gpu-rules.yaml) | The `GpuClockBelowPeers` alert rule: an SM clock more than 10 percent below the fleet median for 10 minutes | Install as `/etc/prometheus/rules/gpu.yaml` and name it under `rule_files` | Prometheus scraping DCGM Exporter |
| [`code/prometheus/alertmanager-route.yaml`](code/prometheus/alertmanager-route.yaml) | Grouping alerts by alert name and rack, so that a failing rack sends one notification. Fragment: the route section only | Merge into `/etc/alertmanager/alertmanager.yml`, and define the `gpu-oncall` receiver | Alertmanager, metrics that carry a `rack` label |
| [`code/runbooks/gpu-clock-below-peers.yaml`](code/runbooks/gpu-clock-below-peers.yaml) | The runbook for the first story. The alert rule links to this file | Not runnable. A structured text file for the engineer on call and for an AI agent | None |
| [`code/runbooks/job-crash-collective-timeout.yaml`](code/runbooks/job-crash-collective-timeout.yaml) | The runbook for the second story | Not runnable. Same format | None |
| [`code/afr.py`](code/afr.py) | Annualized failure rate per component type, or per any other column | `python3 afr.py ASSETS.csv FAILURES.csv AS_OF_DATE [GROUP_COLUMN]` (see the second example after this table) | Python 3.9 or later |

### Try it on a laptop

Run both examples from the `code/` folder.

To reproduce the timeline that the chapter prints:

```bash
python3 merge_timeline.py leaf-07=sample-logs/leaf-07.log node-43=sample-logs/kernel-node-43.log \
    rank-337=sample-logs/rank-337.log rank-0=sample-logs/rank-0.log
```

Output:

```
03:02:11.412  leaf-07   swp14: link down
03:02:11.415  node-43   mlx5_core 0000:1a:00.1 eth3: Link down
03:02:12.020  rank-337  NCCL WARN NET/IB: got completion with error, peer unreachable
03:12:12.031  rank-0    Watchdog caught collective operation timeout: ALLREDUCE ran for 600000 milliseconds
```

To try `afr.py`, write a small failure list first. The folder does not include one. This one says that GPU 1 of `node-43` failed on the night of the crash story, which is made up for the exercise:

```bash
printf 'serial,failed\n1654023014426,2026-12-22\n' > failures.csv
python3 afr.py asset-table.csv failures.csv 2026-12-31 rack
```

Output:

```
rack                      failures  device-days     AFR
r07                              0          584    0.0%
r11                              1          575   63.5%
```

The rate is high only because the sample has two GPUs in each rack. One failure in 575 device-days is 1 divided by (575 divided by 365), or about 63.5 percent a year.

Notes:

- `afr.py` groups by a column named `component` unless you name another one. The sample asset table lists only GPUs and has no `component` column, so pass a group column that it does have, such as `rack` or `node`, as in the example. Without one, the script stops with a `KeyError`. To get the rate per component type, give it an asset list that has a `component` column.
- `afr.py` stops counting a device's days on the day it failed.
- `merge_timeline.py` needs each line to start with an ISO 8601 timestamp, as written by `journalctl -o short-iso-precise --utc`. It skips other lines and reports the count on stderr. The order means nothing unless all clocks are synchronized.
- `preflight_check.sh` covers four of the six points that the chapter lists for a pre-job check. It does not compare the topology with the asset table or check the idle clocks.
- `gpu-clock-below-peers.yaml` is longer than the version that the chapter prints. It adds a temperature step, the BMC event log as evidence, and an `interpretation` block. The chapter names `job-crash-collective-timeout.yaml` but does not print it.
- The metric names are those of DCGM Exporter releases up to 4.8. Release 4.9.0 renamed them. For example, `DCGM_FI_DEV_SM_CLOCK` became `DCGM_FI_DEV_SM_CLOCK_HERTZ`.
- The thresholds 4 and 8 in `gpu-memory-policy.yaml` are examples from the chapter's illustrative fleet. Replace them with your own.
- The stories and their numbers are invented for the chapter. The sample logs and the sample asset table belong to those stories and are not from a real cluster.
- The chapter shows many more commands inline, with sample output, for example `nvidia-smi -q -d PERFORMANCE`, `nvidia-smi -q -d ROW_REMAPPER`, `ipmitool`, `amd-smi ras`, `lspci -vv`, `torchfrtrace`, `dcgmi diag`, `all_reduce_perf`, and `nvbandwidth`. They are not saved as files.

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for key terms, questions, worked exercises, a hands-on lab, and answers.
