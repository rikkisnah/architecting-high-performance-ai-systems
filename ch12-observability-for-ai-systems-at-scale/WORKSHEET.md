# Chapter 12 worksheet: Observability for AI Systems at Scale

Use this worksheet after reading the chapter. The incident it refers to is the chapter's illustrative one: a training job on 64 servers whose step time slips from 4.00 to 4.36 seconds. Answers are at the end, hidden until you open them.

## Learning objectives

After completing this worksheet you should be able to:

- Name the six layers of evidence and the kind of signal each one reports
- Tell metrics, logs, events, and traces apart and say what question each answers
- Choose identity labels and sampling intervals for a telemetry pipeline
- Apply the four-move method to a slow job
- Use scope (one GPU, one node, one rack, several racks) to narrow down a cause
- Triage an Xid event by blast radius without treating the number as a diagnosis
- Read memory and link error counters as rates of change
- Describe a health gate, a node state loop, a good alert, and a four-part runbook

## Key terms

| Term | Definition |
|---|---|
| Observability | Being able to ask a new question about the system and answer it from data you already collect |
| Metric | A number over time, such as clock speed or step time; it shows trends |
| Log | A detailed text record, such as a kernel message; it explains what happened |
| Event | A discrete occurrence that must never be averaged, such as a GPU reset or a link going down |
| Trace | A record that follows one request or step across components and shows where the time went |
| DCGM | NVIDIA's Data Center GPU Manager, the source of GPU metrics on NVIDIA hardware |
| DCGM Exporter | The component that publishes DCGM metrics in a format Prometheus can scrape |
| BMC | Baseboard management controller: the server's out-of-band source for power and cooling data, often reached through Redfish |
| GPU UUID | A GPU identity that survives re-ordering, used as a join key across data sources |
| Asset table | A small table mapping GPU UUID to node, PCI address, slot, and rack, updated whenever a part is swapped |
| Baseline | The expected clocks, bandwidth, and step time recorded at commissioning, used as the reference for comparisons |
| Peer comparison | Judging a GPU against the fleet median instead of against a fixed number |
| Scope | How wide a pattern is: one GPU, one node, one rack, or several racks |
| Xid | An error report from the NVIDIA driver, written to the kernel log |
| Blast radius | How far a fault could reach: application-local, GPU-local, node-wide, or fleet-wide |
| ECC | Error correction in GPU memory; a corrected error was fixed by the hardware, an uncorrected one was not |
| Row remapping | Repair of a degraded memory row by swapping in a spare, usually taking effect after a GPU reset |
| Pre-job gate | A short check before a job that decides whether a node is admitted, warned, quarantined, or sent to maintenance |
| Node state loop | The cycle healthy, suspect, quarantined, diagnosed, repaired, retested, and back to healthy |
| Runbook | A one-page recipe for one alert: trigger, first five minutes, evidence to save, and the condition for return to service |

## Check your understanding

1. List the six layers of evidence from top to bottom.
2. Which of the four kinds of data must never be averaged, and why?
3. What should the first chart on a dashboard show, and why is a GPU at 95 percent utilization not a problem by itself?
4. Why is the GPU UUID a better join key than a GPU index, and what does the asset table add?
5. Why does the chapter warn against putting job IDs on every metric? What should you do instead?
6. Why keep the management plane separate from the data network?
7. Name the four moves for following a symptom to its cause.
8. In the incident, one node out of 64 was throttling. Why did the whole job slow down?
9. Why is an Xid number not a diagnosis? What should you do before anything else when one arrives?
10. A GPU reports a row remap. Is that a reason to replace it? What three things matter?
11. A GPU keeps reporting Xid 79 in the same slot after the GPU itself has been replaced. What does that tell you?
12. What makes an alert worth a page, and how should alerts from one failing rack be grouped?

## Worked exercises

### Exercise 1: Size the slowdown

The baseline step time is 4.00 seconds. On the day of the incident it rises to 4.36 seconds.

a. Compute the step-time increase in percent.
b. Compute how many steps the job completes per hour at each step time, and the loss in steps per hour in percent.
c. Explain why the answers to parts a and b are not the same number.

### Exercise 2: Apply the peer rule

The chapter's rule flags a GPU when its SM clock is below 0.9 times the fleet median. In the incident timeline, 63 nodes run at 1,980 MHz and the 8 GPUs of node 17 drop to 1,590 MHz.

a. What is the fleet median clock across all 512 GPUs during the incident? Why does node 17 not pull it down?
b. Compute the rule's threshold in MHz.
c. How far below the median is node 17, in percent? Does the rule fire?
d. A different GPU runs at 1,800 MHz. Does the rule fire for it?
e. How many GPUs does the rule flag in total, and what does that count tell you about scope?

### Exercise 3: Read the scope

For each pattern, name the scope and the kinds of cause the chapter associates with it.

a. One GPU on one node shows a low clock; the other seven on that node are normal.
b. All eight GPUs on one node show low clocks; neighboring nodes are normal.
c. Every node in one rack shows growing link error counters.
d. Nodes in several racks slowed down on the same day, right after a new driver was rolled out.

### Exercise 4: Total or change?

Two GPUs report corrected memory errors. Their counters at the end of four consecutive jobs are:

| GPU | Job 1 | Job 2 | Job 3 | Job 4 |
|---|---|---|---|---|
| A | 50 | 50 | 50 | 50 |
| B | 2 | 5 | 9 | 14 |

a. Compute the change per job for each GPU.
b. Which GPU deserves attention, and why is the answer not "the one with the bigger total"?
c. Which runbook applies, and what are its first five minutes?
d. GPU B then shows a pending repair. Describe the healthy path from here.

### Exercise 5: Triage an Xid

The kernel log on `node-17` shows `NVRM: Xid (0000:03:00): 79, ...` during a training job.

a. The metrics for this node are labeled by GPU UUID. How do you find out which GPU the PCI address belongs to?
b. Using the chapter's orientation table, what does code 79 mean in plain terms, what class of problem is it, and what is the first response?
c. What evidence do you save, and what should you avoid doing before it is saved?
d. Which blast radius fits, and what action goes with it?
e. A newer driver also logs Xid 154 shortly afterwards. What is it, and which record do you keep?

## Hands-on lab

Parts A to C need a node with NVIDIA GPUs. Part D needs nothing but a text editor. The files are in [`code/`](code/).

### Part A: Read the node's current state

1. On a GPU node, run the two commands in `gpu_clocks_and_slowdown_reasons.sh`.
2. From the first command, note the SM clock, temperature, and power of each GPU. Are all GPUs on the node close to each other?
3. In the second command's output, find the section the chapter describes (named *Clocks Event Reasons* on current drivers and *Clocks Throttle Reasons* on older ones). Which reasons are active? Decide for each whether it is a normal one, such as a power cap set on purpose, or one that needs action.

### Part B: Capture a pre-job snapshot and compare

1. In an empty directory, run `bash preflight_capture.sh`. Confirm that four `preflight-*.txt` files exist.
2. Run a job on the node (any GPU workload will do).
3. In a second empty directory, run the script again, then compare the two sets of files with `diff`.
4. List what a real gate would have to add to this sketch before it could protect a cluster.

### Part C: Try the peer comparison

1. If you have Prometheus scraping DCGM Exporter, paste the expression from `sm_clock_below_fleet_median.promql` into the expression browser.
2. Note how many series it returns on a healthy fleet under load.
3. Change `0.9` to `0.99` and note what happens. What does this tell you about choosing the factor?

### Part D: Write the runbook

Write a one-page runbook for the alert "GPUs on one node below peer clocks", based on the fan incident. Use the chapter's four parts: trigger, first five minutes, evidence to save, and what must be true to return to service. Write the return-to-service line first.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Training job or service; framework and NCCL; GPU and its memory; NVLink, PCIe, and host; RDMA network and storage; rack power and cooling.
2. Events, such as a GPU reset, a link going down, or an Xid. Each one matters individually, and averaging or sampling can hide or miss it. That is why driver events are streamed as they happen.
3. The user's pain: step time, tokens per second, or request latency. High utilization is what training is supposed to look like; it only becomes a problem when the job is also slow.
4. The UUID survives re-ordering, whereas an index such as `gpu=3` cannot be matched to a PCI address in a kernel message. The asset table maps UUID to node, PCI address, slot, and rack, so records from different sources can be joined, provided it is updated at every part swap.
5. With thousands of short jobs, the number of label values grows so large that the time series database becomes slow. Put job IDs on the scheduler records and join at query time.
6. If the data network is what broke, you still need the BMC to tell you. Out-of-band data matters most for power and cooling incidents: when every GPU in a server drops its clocks at once, the GPU reports the effect and the BMC may hold the cause.
7. Compare with the baseline; ask which resource changed; find the scope; look one layer down.
8. Training steps wait for the slowest worker at every synchronization, so one weak node sets the pace for the whole job.
9. Meanings differ by product and driver, so the vendor's catalog is the source of truth for what a code means and what to do first. Before anything else, stop new work on the affected resource and save the evidence, and avoid repeated resets until the logs are saved. Then classify the cause with the catalog.
10. No. A remap is the repair mechanism doing its job. What matters is whether the remap completed, whether the failure flag is set, and whether errors keep coming.
11. The problem is the slot, the power, or the board, not the GPU.
12. It must mean that someone has to do something: a user-visible symptom, an event that needs containment, or a trend that will become one. Everything else belongs on a dashboard. Group alerts by failure domain, so that a failing rack sends one page and not 72.

### Worked exercises

**Exercise 1**

a. (4.36 - 4.00) / 4.00 = 9 percent.
b. 3,600 / 4.00 = 900 steps per hour. 3,600 / 4.36 = about 826 steps per hour. The loss is about 74 steps per hour, or about 8.3 percent.
c. Step time and throughput are reciprocals. A 9 percent longer step means throughput of 1 / 1.09 = 91.7 percent of baseline, which is an 8.3 percent loss.

**Exercise 2**

a. 1,980 MHz. Only 8 of 512 GPUs are slow, so the middle value of the fleet is unchanged. This is why a median is a sturdy reference for a peer comparison.
b. 0.9 x 1,980 = 1,782 MHz.
c. (1,980 - 1,590) / 1,980 = about 19.7 percent, which the chapter describes as about 20 percent. 1,590 is below 1,782, so the rule fires.
d. No. 1,800 MHz is about 9.1 percent below the median and above the 1,782 MHz threshold.
e. Eight, all on node 17. Eight GPUs on one node and none elsewhere means the scope is one node, which points at the chassis and not at a single GPU.

**Exercise 3**

a. One GPU: that GPU, its cooling, or its memory.
b. One node: chassis power, airflow, fans, or PCIe. This is the incident in the chapter, and the cause was a failed fan.
c. One rack: rack power, coolant, a switch, or firmware.
d. Several racks: a facility zone, a software release, or the workload. The timing here points at the software release.

**Exercise 4**

a. GPU A: 0, 0, 0 per job. GPU B: +3, +4, +5 per job.
b. GPU B. The useful signal is the change over a window, not the total. A's count of 50 has not moved, so it is history. B's count rises in every job, and the rise is growing, which is the pattern of a part wearing out.
c. The "corrected ECC rate rising" runbook. First five minutes: confirm that the rate rises across jobs, and move new work away from the GPU. Save the ECC and remap state, a peer comparison, and the driver version.
d. Repair pending, then a GPU reset, then repair complete, then stable on retest. If instead the repair fails or an uncorrected error appears, the blocking path applies: drain, keep logs, vendor diagnostic, repair or replace, and full requalification.

**Exercise 5**

a. Look up the PCI address `0000:03:00` on `node-17` in the asset table, which maps GPU UUID to node, PCI address, slot, and rack.
b. The GPU fell off the PCIe bus. It is classed as a platform problem. First response: check the PCIe path and power, not only the GPU. The table is for orientation only, so confirm against the current vendor catalog before acting.
c. The full kernel log, the output of `nvidia-smi -q`, the job and rank, the GPU UUID, and the driver version. Avoid repeated resets before the logs are saved.
d. The chapter does not assign a radius to each code; you judge it from the evidence. A GPU that has left the bus is at least GPU-local (stop work on the GPU and reset it), and because the class is platform and the first response looks at the PCIe path and power, draining the node while you check is a defensible choice. Repeats on the same GPU move the response one step wider. The chapter also lists Xid 79 among the events worth a page because it needs containment.
e. Xid 154 is a summary of the recovery action for an earlier event. Keep the first Xid as well as the summary.

### Hands-on lab

**Part A.** There is no fixed output; it depends on your hardware. On a healthy node under the same load, GPUs should sit close to each other. An administrator's power cap is a normal reason. Thermal slowdown and hardware slowdown are not normal, and a throttling node should be treated as a cooling problem until proven otherwise.

**Part B.** The script writes `preflight-nvidia-smi.txt`, `preflight-topology.txt`, `preflight-dcgm.txt`, and `preflight-xid.txt`. The Xid file may be empty, and the script still succeeds because of the `|| true` at the end of that line. In the comparison, look for a changed topology, new Xid lines, and changed error counters. A real gate would parse structured output instead of saving text, tie every finding to the GPU UUID, return a decision (admit, admit with warning, quarantine, or needs maintenance), and change the node's state in the scheduler. A failed check that lives only in a file protects nobody.

**Part C.** On a healthy fleet under uniform load the expression should return few or no series. With `0.99` it will typically flag GPUs that differ from the median only slightly, which is noise and not a fault. The factor has to be loose enough to ignore normal spread and tight enough to catch a real drop. The chapter's incident was a drop of about 20 percent, well beyond the 10 percent line.

**Part D.** One possible answer, built from the chapter's thermal runbook and incident:

- Back in service when: clocks match peers under load, cooling is repaired, and the job's step time is back at the baseline.
- Trigger: the GPUs of one node are more than 10 percent below the fleet median SM clock, or step time is well over baseline.
- First five minutes: read the clock event reasons on the node, compare with peers to confirm the scope is one node, and open the BMC data for the same hours.
- Evidence to save: temperatures including inlet temperature, power limit, and fan and coolant data, together with the clock and step-time charts.

After the incident, update the runbook and the baseline so that the alert fires earlier next time. In the chapter's story, the alert that fired at hour six should fire at hour four.

</details>
