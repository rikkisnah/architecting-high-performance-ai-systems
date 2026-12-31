# Chapter 12 worksheet: Observability for AI Systems at Scale

Use this worksheet after reading the chapter. It refers to the chapter's two illustrative stories on one training job, which runs on 64 servers with eight GPUs each. In the first, the step time slips from 4.00 to 4.36 seconds. In the second, the job dies at 3 a.m. and every server reports a timeout. Answers are at the end, hidden until you open them.

## Learning objectives

After completing this worksheet you should be able to:

- Name the six layers of evidence and the four kinds of data that fill them
- Choose identity labels, an asset table, and sampling intervals for a telemetry pipeline
- Apply the four moves to a slow job and the four steps to a crashed job
- Map a rank to a node, a GPU, a NIC, and a switch port
- Read Xid events, AMD error records, ECC counts, row remapping state, and link counters
- Describe the node state loop, the four decisions of a check, and passive and active checks
- Write an alert with a hold time and a runbook that a person or an AI agent can follow
- Compute an annualized failure rate and use it to size a spare pool

## Key terms

| Term | Definition |
|---|---|
| Observability | Being able to ask a new question about the system and answer it from data you already hold |
| Monitoring | The narrower habit of watching for problems that you already know about |
| Metric | A number over time, such as clock speed or step time; it shows trends |
| Log | A detailed text record, such as a kernel message |
| Event | A single occurrence, such as a GPU reset or a link going down; you count every one and never sample or average it |
| Trace | A record that follows one request or training step across components; in this chapter, the record each worker keeps of its own collectives |
| Collective | An operation, such as an all-reduce, in which every GPU of the job exchanges data with the others |
| Rank | One worker process of the job; in the chapter's job, each rank drives one GPU |
| Telemetry pipeline | The path data takes from the hardware to the people and programs that act on it |
| DCGM Exporter | The component that publishes NVIDIA's DCGM metrics in a format Prometheus can scrape |
| BMC | Baseboard management controller: a small computer on the motherboard that reports power, temperature, fan, and hardware events over its own network |
| Label | A name and value pair attached to a record, such as `hostname="node-17"` |
| Asset table | A table with one row per GPU: UUID, PCI address, slot, serial number, firmware version, and the NIC and switch port beside it |
| Scope | The set of GPUs, nodes, or racks that show a symptom |
| Xid | An error report from the NVIDIA driver, written to the kernel log |
| AFID | AMD Field ID: a numeric ID for a known error condition, decoded from a CPER record with `amd-smi` |
| Blast radius | The largest set of work an error can damage: application-local, GPU-local, node-wide, or fleet-wide |
| ECC | Error correction code: extra bits that let the hardware detect a flipped bit and, in most cases, repair it |
| Row remapping | Replacing a bad memory row with a spare; it takes effect at the next GPU reset |
| Flight Recorder | A ring buffer inside each PyTorch process that keeps the most recent collectives and writes them to a file when the watchdog times out |
| Health check | A small program that runs on a schedule, tests one thing, and reports the result |
| Passive check | A check that only reads what the system already reports: counters, logs, and sensors |
| Active check | A check that puts real load on the hardware and compares the result with the baseline |
| Hold time | How long an alert's condition must stay true before the alert fires |
| Runbook | A one-page recipe for one alert: trigger, first five minutes, evidence to save, and what must be true before return to service |
| AFR | Annualized failure rate: failures divided by (device-days divided by 365) |

## Check your understanding

1. List the six layers of evidence from top to bottom.
2. What question does each of the four kinds of data answer?
3. What is the first chart to build, and why is a GPU at 95 percent utilization not a problem by itself?
4. Why should you join records on the GPU UUID, the PCI address, or the serial number, and never on the GPU index?
5. Why does the chapter recommend streaming switch telemetry over polling it?
6. What can the BMC tell you when the data network is down, and what can it not tell you?
7. Name the four moves for a slow job and the four steps for a crashed job.
8. In the *Clocks Event Reasons* section, which reasons are normal, which are thermal, and which points at power?
9. Why is time synchronization part of observability?
10. A crashed job leaves 512 reports of a timeout. How many of them should you treat as victims, and why?
11. A GPU shows *Pending: Yes* in the row remapper output. What does the operator have to do?
12. What are the four decisions a check can return, and why must the decision reach the scheduler?
13. In which three cases should an alert page a person?
14. What three details in the chapter's runbook file are there for an AI agent, and which actions need a person's approval?

## Worked exercises

### Exercise 1: Size the slowdown

The baseline step time is 4.00 seconds. On Tuesday it is 4.36 seconds.

a. Compute the step-time increase in percent.
b. The first panel of the chapter's cluster dashboard shows step time divided by baseline. What does it show for this job?
c. Why compare with the baseline and not with yesterday's value?

### Exercise 2: Apply the peer rule

The alert rule flags a GPU whose SM clock is below 0.9 times the fleet median. On Tuesday, the GPUs of 63 nodes report about 1,980 MHz. The query returns eight series, all from `node-17`, with values such as 1,590, 1,575, and 1,605 MHz.

a. Compute the rule's threshold in MHz, taking 1,980 MHz as the median.
b. How far below the median is a GPU at 1,590 MHz, in percent?
c. Eight GPUs on one node, and none on the other nodes of rack `r07`. What is the scope, and what kind of cause does it point to?
d. The rule's hold time is 10 minutes. Why not zero, and why not two hours?

### Exercise 3: From a rank to a first event

The Flight Recorder analyzer reports that rank 337 never joined the all-reduce that timed out. Each server has 8 GPUs.

a. Divide the rank by 8. Which server in the job's node list is it, and which local GPU?
b. The node list gives `node-43`. Use the sample asset table in `code/asset-table.csv` to find the NIC and the switch port of that GPU.
c. The merged timeline has four events: 03:02:11.412 (`leaf-07`, link down on `swp14`), 03:02:11.415 (`node-43`, link down), 03:02:12.020 (rank 337, NCCL transport error), and 03:12:12.031 (rank 0, watchdog timeout). How long after the first event did each of the others come?
d. Which event is the candidate cause, and what does its kind point at?
e. Why did the job hang for ten minutes when a dead link usually takes a job down in about a minute?
f. Name the two fixes.

### Exercise 4: Apply the memory policy

Use the policy in `code/gpu-memory-policy.yaml` and Table 12.5. Say which block of the policy applies to each GPU and what happens next.

a. GPU A's corrected error count rose by six a day for three days.
b. The pre-job check then finds *Pending: Yes* on GPU A, resets it, and finds *Pending: No* with no failure flag.
c. GPU B logs Xid 48.
d. GPU C still shows *Remapping Failure Occurred: Yes* after a reset.
e. GPU D has a corrected error count of 50 that has not moved in months.
f. Why should you not copy the numbers 4 and 8 from this file into your own policy?

### Exercise 5: AFR and the spare pool

a. 1,000 fans each ran for 365 days, and 30 of them failed. Compute the AFR.
b. The cluster has 512 GPUs. At an AFR of 3 percent, how many GPU failures do you expect a month?
c. A replacement takes three weeks to arrive. How many spares does the chapter say to keep on site?
d. Transceivers from one lot fail at 6 percent a year and the rest at 1 percent. Which of the four uses of fleet data is this?
e. Your plot of failures by months in service has a tall left edge. What does that mean, and what do you do?

## Hands-on lab

Parts A and B need only Python 3.9 or later. Part C needs a node with NVIDIA GPUs. Part D needs Prometheus scraping DCGM Exporter. Part E needs a text editor. The files are in [`code/`](code/). Run the commands from that folder.

### Part A: Merge the crash timeline, then break the clock

1. Run the command below and confirm that it prints four lines, with `leaf-07` first.

   ```bash
   python3 merge_timeline.py leaf-07=sample-logs/leaf-07.log node-43=sample-logs/kernel-node-43.log \
       rank-337=sample-logs/rank-337.log rank-0=sample-logs/rank-0.log
   ```

2. Copy `sample-logs/leaf-07.log` to a new file. In the copy, change the seconds from `11.412` to `13.412`, as if the switch's clock ran two seconds fast.
3. Run the command again with the copy in place of `leaf-07.log`. Which source is first now, and where is the switch's line?
4. Add a line with no timestamp to the copy and run the command once more. What does the script report?

### Part B: Look up a GPU and compute an AFR

1. Run `grep "^node-43,1," asset-table.csv`. Read the NIC and the switch port from the row.
2. Create a failure list and compute the AFR by rack:

   ```bash
   printf 'serial,failed\n1654023014426,2026-12-22\n' > failures.csv
   python3 afr.py asset-table.csv failures.csv 2026-12-31 rack
   ```

3. Check the result for rack `r11` by hand with the chapter's formula. The script stops counting a device's days on the day it failed.
4. Run the command again without the word `rack`. What happens, and why?

### Part C: Read a GPU node

1. Run `nvidia-smi --query-gpu=index,uuid,clocks.sm,temperature.gpu,power.draw --format=csv`. Are all GPUs on the node close to each other?
2. Run `nvidia-smi -q -d PERFORMANCE`. Which clock event reasons are active? Sort each into normal, thermal, or power.
3. Run `nvidia-smi -q -d ROW_REMAPPER`. For each GPU, read *Pending* and *Remapping Failure Occurred*. Which path is each GPU on?
4. Run `sudo dmesg -T | grep -i "NVRM: Xid"`. If a line appears, note the PCI address and the code, and look the code up in the vendor catalog.

### Part D: Try the peer comparison

1. Paste the expression from `prometheus/gpu-rules.yaml` into the Prometheus web interface. If your exporter is release 4.9.0 or later, use the metric name that `curl -s localhost:9400/metrics` prints on a node.
2. Note how many series it returns on a healthy fleet under load.
3. Change `0.9` to `0.99` and note what happens. What does this tell you about choosing the factor?

### Part E: Write a runbook

Write a runbook for the alert "corrected ECC rate rising" in the format of the two files in `runbooks/`. Use the row for it in Table 12.8. Write the `back_in_service_when` line first, mark each step as read-only or not, and list the actions that need a person's approval.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Training job or service; framework and NCCL; GPU and its high-bandwidth memory; NVLink and PCIe; RDMA network and storage; rack power and cooling.
2. Metrics: how much, and is it changing? Logs: what exactly happened? Events: did it happen, and when? Traces: where did the time go?
3. The user's pain: step time, tokens per second, or request latency. High utilization is what training is supposed to look like. It becomes a problem only when the job is also slow.
4. A logical number is not stable. `CUDA_VISIBLE_DEVICES` renumbers the GPUs that a job sees, CUDA's default device order is not always the PCI order that `nvidia-smi` uses, and a swapped part can change the order again.
5. With streaming, the switch pushes each sample as it is taken, so the collector receives it sooner and with the switch's own timestamp. With polling, the collector has to ask for every value on every switch, which becomes slow and uneven as the fabric grows. SNMP stays as the fallback for older switches.
6. It tells you the node's own power, temperature, fan, and hardware events. It cannot tell you why the data network failed, because the switches hold that story.
7. Moves: compare with the baseline, ask which resource changed, find the scope, look one layer down. Steps: save the evidence before the restart, find the rank that is behind, map the rank to hardware, merge the logs and read the earliest event.
8. Normal: *Idle*, *Applications Clocks Setting*, and *SW Power Cap*. Thermal: *SW Thermal Slowdown* and *HW Thermal Slowdown*, the second being more serious. Power: *HW Power Brake Slowdown*, which makes a power supply or power shelf the suspect.
9. The root cause is found by sorting events from many machines by timestamp and reading the earliest. If one server's clock runs two seconds fast, its effects can appear to come before their cause. Without a shared clock, a merged log is a guess.
10. 511. Every rank waits for every other rank at each collective, so when one rank stops, all the others report a timeout. A report says that a rank was a victim, not whose victim.
11. Let the repair finish: reset the GPU, or reboot the node, between jobs. A pre-job check can do this without a person.
12. Let the job start, let it start with a warning, quarantine the node, or mark it as needing maintenance. A failed check that lives only in a log file protects nobody.
13. A symptom the user can see, an event that needs containment, and a trend that will become one of the first two. Everything else belongs on a dashboard.
14. Each command is written in full with a placeholder that the alert's labels fill in, each step is marked as read-only or not, and the last line lists the actions the agent must not take alone. A drain, a reset, and a return to service need a person's approval.

### Worked exercises

**Exercise 1**

a. (4.36 - 4.00) / 4.00 = 9 percent.
b. 4.36 / 4.00 = 1.09.
c. Yesterday may already have drifted. The baseline is the value saved at commissioning for this model, batch size, and layout. It holds only while the job's shape stays the same.

**Exercise 2**

a. 0.9 x 1,980 = 1,782 MHz.
b. (1,980 - 1,590) / 1,980 = about 19.7 percent, which the chapter calls about 20 percent.
c. One node. Suspect something that the GPUs of that node share, such as its fans or its power. In the story it was a failed fan.
d. A GPU's clock dips for a few seconds whenever a job starts or saves a checkpoint, so a hold time of zero would fire on harmless blips. The hold time must also be shorter than the time in which the fault does real damage. The old step-time rule waited two hours, which is why the alert in the story fired at hour six.

**Exercise 3**

a. 337 divided by 8 is 42 with a remainder of 1. Counting from zero, that is local GPU 1 on server number 42, which is the 43rd server in the node list.
b. The row that starts with `node-43,1,` shows NIC `mlx5_1` and switch port `leaf-07:swp14`.
c. The NIC's link-down came 3 milliseconds later. The NCCL error came 0.608 seconds later. The watchdog timeout came 10 minutes and 0.619 seconds later.
d. The link-down on `leaf-07` port `swp14`. A link-down on the NIC port or on the switch port points at the communication channel, not at the GPU. GPU 1 had no Xid.
e. An old job template had set `TORCH_NCCL_ASYNC_ERROR_HANDLING` to 0. Rank 337 logged the error and stayed inside the collective. It had not exited, so nothing restarted it, and the other ranks waited until the collective timeout of ten minutes expired.
f. Swap the failed optical transceiver, and remove the override from the job template so that the next dead link costs one minute, not ten.

**Exercise 4**

a. `warn_and_watch`: six a day is above 4, and it held for 3 days. The scheduler marks the node as suspect.
b. The GPU is on the healthy path. It stays in service with a note.
c. `quarantine_and_diagnose`: Xid 48 is in the list. Table 12.5 calls it a double-bit ECC error: stop work, keep the counters, fail the GPU.
d. `return_to_vendor`: run the vendor's field diagnostic and open a case with its result and the saved logs attached. The driver sets the flag when a bank has no spare row left for the repair it needs.
e. None. A count that has not moved in months is history. The useful signal is the change over a window, not the total.
f. They are examples from the chapter's illustrative fleet. Error behavior depends on the GPU generation, the platform, and the workload, so another site's threshold may flag half of your fleet, or none of it. Record your own daily increases for at least a month and set the level just above what your healthy GPUs do.

**Exercise 5**

a. 30 / (365,000 / 365) = 30 / 1,000 = 3 percent.
b. 512 x 0.03 / 12 = about 1.3 a month.
c. At least two.
d. Evidence for vendor and RMA conversations. A failure rate by lot gives the vendor something specific to investigate.
e. Too many early failures escaped burn-in. Lengthen the burn-in, or add the test that would have caught them.

### Hands-on lab

**Part A.** The first run prints the four lines that the chapter shows: `leaf-07` at 03:02:11.412, `node-43` at 03:02:11.415, `rank-337` at 03:02:12.020, and `rank-0` at 03:12:12.031. With the switch's clock two seconds fast, `node-43` is first and the switch's line moves to third place, after the NCCL error. The switch now looks like an effect and not the first witness. This is why the chapter treats clock offset as a metric to watch. A line with no timestamp is left out, and the script prints `skipped 1 lines without a timestamp` on stderr.

**Part B.** The row shows `mlx5_1` and `leaf-07:swp14`. The script prints 0 failures and 584 device-days for `r07`, and 1 failure and 575 device-days for `r11`, with AFRs of 0.0 and 63.5 percent. By hand for `r11`: one GPU ran from 2026-03-14 to 2026-12-31, which is 292 days, and the failed one ran until 2026-12-22, which is 283 days. 1 / (575 / 365) = about 0.635. The rate is high only because the sample is tiny. Without `rack`, the script looks for a column named `component`, which the sample asset table does not have, and stops with a `KeyError`.

**Part C.** There is no fixed output; it depends on your hardware. On a healthy node under the same load, the GPUs should sit close to each other. *Pending: No* and *Remapping Failure Occurred: No* are the healthy answers. *Pending: Yes* means a repair is waiting for a reset. A failure flag of *Yes* puts the GPU on the blocking path. An Xid number is not a diagnosis, so check the current catalog before you act on a code.

**Part D.** On a healthy fleet under uniform load the expression should return few or no series. The chapter does not give a result for `0.99`. Expect it to flag GPUs that differ from the median only slightly. The factor has to be loose enough to ignore normal spread and tight enough to catch a real drop. The drop in the story was about 20 percent, well beyond the 10 percent line.

**Part E.** One possible answer, built from the row in Table 12.8:

- `back_in_service_when`: the rate is flat after repair or retest, or the GPU goes to vendor diagnostics.
- `trigger`: the corrected error count rises across several jobs. A slow trend like this takes a hold time of hours or days.
- `first_five_minutes`: confirm that the rate rises across jobs, with `nvidia-smi -q -d ROW_REMAPPER` as a read-only step, and move new work away from the GPU.
- `evidence_to_save`: ECC and remap state, a peer comparison, and the driver version.
- `needs_human_approval`: drain, reset, and return to service.

</details>
