<!-- #ai-assisted with OCA/OpenAI Model with human supervision -->

# Chapter 12: scripts, rules, and runbooks

The longer listings from Chapter 12 (Observability for AI Systems at Scale), with the files that the chapter refers to but prints only in part.

| File | Chapter section | What it does | Needs |
|---|---|---|---|
| `asset-table.csv` | Labeling with one identity | Four sample rows of the asset table | Nothing |
| `refresh_asset_table.sh` | Labeling with one identity | Prints this node's asset table rows from `nvidia-smi` and an inventory file | An NVIDIA GPU node |
| `prometheus/gpu-nodes-targets.yaml` | Labeling with one identity | A Prometheus target file that adds rack and zone labels (the node name comes from the exporter's `hostname` label) | Prometheus |
| `gpu-memory-policy.yaml` | Setting thresholds for your own fleet | The memory error policy, with example thresholds | Nothing |
| `merge_timeline.py` | Following a crash to its first event | Merges log files into one timeline, earliest event first | Python 3.9 or later |
| `sample-logs/` | Following a crash to its first event | The four log files of the crash story | Nothing |
| `preflight_check.sh` | Deciding when checks run | A pre-job check that prints a JSON decision and exits non-zero to quarantine | An NVIDIA GPU node with DCGM |
| `prometheus/gpu-rules.yaml` | Alerting on actions, not on numbers | The `GpuClockBelowPeers` alert rule | Prometheus scraping DCGM Exporter |
| `prometheus/alertmanager-route.yaml` | Alerting on actions, not on numbers | Grouping alerts by rack | Alertmanager |
| `runbooks/gpu-clock-below-peers.yaml` | Keeping a runbook for every alert | The runbook for the first story | Nothing |
| `runbooks/job-crash-collective-timeout.yaml` | Keeping a runbook for every alert | The runbook for the second story | Nothing |
| `afr.py` | Watching the fleet over months | AFR per component type, or per any other column | Python 3.9 or later |

## What was run and what was not

`merge_timeline.py` and `afr.py` run anywhere and are covered by `tests/test_chapter12_code.py`. To reproduce the timeline that the chapter prints:

```bash
python3 merge_timeline.py leaf-07=sample-logs/leaf-07.log node-43=sample-logs/kernel-node-43.log \
    rank-337=sample-logs/rank-337.log rank-0=sample-logs/rank-0.log
```

The two shell scripts need a GPU node, so they were checked for syntax only (`bash -n`). The YAML files were not loaded into a live Prometheus or Alertmanager. The metric names are those of DCGM Exporter up to 4.8; release 4.9.0 renamed them (`DCGM_FI_DEV_SM_CLOCK` became `DCGM_FI_DEV_SM_CLOCK_HERTZ`).
