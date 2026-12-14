# Chapter 10 worksheet: Burn-in, Validation, and Commissioning

Use this worksheet after reading the chapter. Sample outputs and reference numbers quoted here come from the chapter, where they are marked as illustrative or tied to a specific published configuration. They are for practice, not thresholds to accept hardware against. Answers are at the end, hidden until you open them.

## Learning objectives

After completing this worksheet you should be able to:

- Explain the bathtub curve and why scale and coupling raise the stakes for AI clusters
- Lay out the six phases of a burn-in campaign and say why each sits where it does
- Read a diagnostic report by its reasons, and distinguish a skip, a setup failure, and a hardware failure
- Read counters as before-and-after differences and define stop conditions in advance
- Convert between line rate, algbw, and busbw, and judge a result against an expected value
- Use pair tests and bisection to find a slow node or link
- Write acceptance criteria that include what happens on failure
- Describe the six commissioning gates and the parts of a commissioning orchestrator

## Key terms

| Term | Definition |
|---|---|
| Commissioning | Everything between delivery of the hardware and the day it is declared ready for production |
| Burn-in | Running hardware hard on purpose to shake out early failures before users depend on it |
| Validation | Measuring the cluster and comparing the numbers with what was promised |
| Bathtub curve | Failure rate over time: high and falling early (infant mortality), low and flat in useful life, rising again at wear-out |
| L10, L11, L12 | Informal manufacturing test levels: one complete server, a cabled rack with its switches, and several racks as one cluster with software |
| Golden settings | The approved list of versions and settings each node is compared against before stress tests may start |
| Gate | A go or no-go checkpoint that closes only when evidence is saved and failures are triaged |
| Scale-up traffic | Traffic between GPUs inside one tightly coupled domain, over NVLink or XGMI |
| Scale-out traffic | Traffic between those domains, over InfiniBand or RoCE |
| Front-end traffic | Traffic from servers to storage, users, the control plane, and the BMC |
| DCGM | NVIDIA's Data Center GPU Manager; its `dcgmi diag` command runs diagnostics in four cumulative levels |
| RVS and AGFHC | AMD's ROCm Validation Suite and GPU Field Health Check, the node validation tools for Instinct GPUs |
| Xid | An error line the NVIDIA driver writes to the kernel log; the number is not a diagnosis by itself |
| FEC | Forward error correction: redundant data that lets a receiver repair damaged bits without retransmission |
| Effective (post-FEC) errors | Bit errors that survived correction and reached the protocol; on a healthy link this should be zero |
| Link flap | A link going down and coming back up, which also resets its counters |
| algbw | Message size divided by time in an NCCL test |
| busbw | algbw corrected for how much data the collective must move, so it can be compared with link speed |
| Bisection | Halving the node set repeatedly and keeping the slow half until the slow node is isolated |
| Quarantine | Holding a failed node out of production with its evidence kept, until it passes the gates again from the one it failed |

## Check your understanding

1. What are the three regions of the bathtub curve, and where does burn-in sit?
2. Give the two reasons burn-in matters more for AI clusters than for ordinary servers.
3. A vendor delivers a rack with a clean L11 report. Why repeat the tests in your own building?
4. What does a golden settings check do, and why must it pass before stress tests start?
5. List the six burn-in phases in order. Why does the single-node phase come before any link test?
6. Name the three traffic directions and one typical failure in each.
7. A GPU arrives with 50 corrected memory errors. Another gains 50 during a four-hour stress run. Which is the finding, and why?
8. State the three rules for reading a DCGM report.
9. During stress, a GPU lowers its clock. When is that normal, and when is it a reason to stop?
10. Why should you check link health before measuring bandwidth, and why can a flapping link look clean?
11. Why must every recorded baseline state which collective algorithm ran?
12. What are the three rules for handling failures, and what must be recorded when an exception is granted?

## Worked exercises

### Exercise 1: Defects at scale

Suppose one GPU in a hundred has an early-life defect.

a. How many defective GPUs do you expect on day one in a 256-GPU cluster and in a 1,024-GPU cluster?
b. A published study measured a mean time to failure of about 48 days for jobs on 8 GPUs and about 8 hours for jobs on 1,024 GPUs in the same clusters. What explains the difference if the hardware is the same?
c. The same study found that removing its lemon nodes cut the failure rate of jobs on 512 or more GPUs from 14 percent to 4 percent. What share of each cluster were those nodes, and what data was needed to find them?

### Exercise 2: Line rate, algbw, and busbw

For an all-reduce over n ranks, busbw = algbw x 2(n - 1) / n.

a. A 400 Gb/s port has what line rate in GB/s? A pairwise test averages 391.87 Gb/s. Convert it to GB/s and to a percentage of line rate.
b. Compute the busbw factor for 16 ranks and for 8 ranks.
c. A two-node, 16-rank run reports algbw values of 30.00, 150.00, 195.00, and 197.50 GB/s at 8 MB, 128 MB, 1 GB, and 8 GB. Compute busbw for each, and say which rows you would read as the result.
d. The run was started with `-c 1`. What must the `#wrong` column show, and why does it matter?

### Exercise 3: Judge a pair

A phase 3 record for the pair node01 and node02 shows 392.4 and 391.8 Gb/s on its two NICs, an all-reduce busbw of 368.7 GB/s at 1 GB, no flaps, no effective errors, and no switch discards.

a. Apply the first quick check: is each NIC within about 5 percent of a 400 Gb/s line rate?
b. The single-node ring all-reduce on this hardware is about 370 GB/s. Apply the second quick check to the two-node result.
c. Another pair posts 392 and 310 Gb/s on its two NICs. How far below line rate is the slow NIC, what do the rules of thumb suggest, and what is the correct first action?
d. An H100 data sheet lists 900 GB/s of NVLink bandwidth. Why is a single-node ring all-reduce of about 370 GB/s healthy and not a sign of a problem?

### Exercise 4: Add up an acceptance schedule

AMD's public acceptance guide, as the chapter summarizes it, sets a minimum single-node AGFHC sequence of about two hours of all_lvl5, four two-hour hbm_lvl5 iterations, one hour of gfx_lvl4, three hours of miniHPL, and ten minutes of pcie_lvl2. Multi-node RCCL then runs for ten hours and real training jobs for 24 hours.

a. Add up the single-node sequence, ignoring the short cool-downs.
b. Add up the whole sequence.
c. Compare with the DCGM levels on NVIDIA: what are the quoted upper bounds for Levels 1 to 4 on an eight-GPU Hopper system, and what is each level used for?
d. A soak fails at hour 20. A node is swapped and the soak then runs clean for two more hours. How long a soak has the cluster passed?

### Exercise 5: Read the telemetry and bisect

a. In the telemetry sample, the last column is a bitmask: 0x4 is a software power cap, 0x20 a software thermal slowdown, 0x40 a hardware thermal slowdown, and 0x80 a hardware power brake. GPUs 0 and 1 show 0x4 at 1,755 MHz and about 700 W. GPU 5 shows 0x40 at 87 C and 1,410 MHz. Which GPU do you stop for?
b. What would a value of 0x44 mean?
c. In an air-cooled chassis, a GPU runs ten degrees hotter than the GPU beside it. Is that a fault? What comparison settles it?
d. A whole-cluster all-reduce on 64 nodes comes in low. Each round you split the suspect set in half and keep the slow half. How many rounds isolate one slow node? How many would 1,024 nodes need?
e. During bisection one half returns a low number once. What do you do before opening a ticket, and what should you check before pulling a node?

## Hands-on lab

### Part A: Read the evidence records (no cluster needed)

The two JSON files in [`code/`](code/) are the chapter's illustrative evidence records. From inside `code/`, save the following as a scratch file and run it with `python3`:

```python
import json

LINE_RATE_GBPS = 400

record = json.load(open("phase3_pair_record.json"))
for nic, gbps in record["ib_write_bw_gbps"].items():
    print(nic, gbps, "Gb/s =", round(gbps / 8, 2), "GB/s,",
          round(100 * gbps / LINE_RATE_GBPS, 1), "% of line rate")

diag = json.load(open("dcgm_diag_record.json"))
for category in diag["DCGM GPU Diagnostic"]["test_categories"]:
    for test in category["tests"]:
        for result in test["results"]:
            if result["status"] != "Pass":
                reasons = [w["warning"] for w in result.get("warnings", [])]
                print(test["name"], "GPU", result["gpu_id"], result["status"], reasons)
```

1. Does the pair pass the 5 percent check on both NICs?
2. Which GPU failed which test, and what is the reason? Which team should look at it first?
3. Edit a copy of the pair record so that `mlx5_1` reads 310.0 and run again. What does the record now point at?
4. Extend the script so that it prints a verdict of your own for the pair, using the checks in the chapter. Decide what your script should print when a field is missing, keeping in mind that only a clear pass counts as a pass.

### Part B: Read the sample outputs (no cluster needed)

Open each file in `code/sample-output/` and write one sentence stating what decision it supports. Pay particular attention to `leaf_switch_snapshot.txt`, `ecc_before_after.txt`, and `dcgm_three_rules.txt`.

### Part C: Run Gate 3 on one node (needs an NVIDIA GPU node)

1. Run the first five commands in `gate3_ten_commands.sh` and save the output. This is your pre-stress snapshot.
2. Run command 6 and keep `diag.json`. While it runs, use `watch_gpu_telemetry.sh` in a second terminal.
3. Run commands 7 to 10 if the tools are built on your node.
4. Repeat commands 4 and 5 and compare with the snapshot from step 1.
5. Write down the configuration, versions, scale, NCCL settings, and date beside your results. These first clean runs are your baseline.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Early failures (infant mortality) where the rate starts high and falls quickly, useful life where failures are random and rare, and wear-out where the rate climbs again. Burn-in sits in the early-failure region, so that those failures happen before handoff to production.
2. Scale: a defect rate that looks fine per part becomes a certainty per cluster. Coupling: a training job runs at the speed of its slowest participant and crashes on the first broken one, so one bad part costs the whole job.
3. The report describes the rack as it left the factory. Shipping, lifting, levelling, and partial re-cabling can back a transceiver out, unseat a connector, or loosen a DIMM or cold plate.
4. It compares each node with the approved list of serials, firmware, driver, library, and tool versions and settings, and blocks stress tests until every node matches. A test on a drifted node proves nothing and cannot be repeated, and drift such as mismatched NIC firmware produces misleading numbers later.
5. Phase 0 inventory and configuration; 1 single node with no network; 2 links inside the node; 3 node pairs and leaf groups; 4 whole cluster; 5 soak with a real workload. The single-node phase comes first so that a weak GPU is found where a cable cannot be blamed. Each layer adds one new set of possible causes.
6. Scale-up, inside the box: a down NVLink or a PCIe link at the wrong width. Scale-out, east-west: a cable with rising bit errors, a flapping port, or a slow pair. Front-end, north-south: a slow checkpoint or a node the scheduler cannot reach.
7. The GPU that gained 50 during the run. The difference between the before and after snapshots is the evidence; a count that predates the test and has not moved is not news.
8. A skip is not a pass (treat an unexpected skip as a setup failure). Read the reason, not the verdict. Know the tool's limit: DCGM is a readiness check, not the way to decide a return, so after two failures stop retesting and open the vendor's process.
9. It is normal when the GPU is held at its power cap and lowers its clock to stay inside it. It is a reason to stop when the driver reports a hardware slowdown, a thermal violation, or a power brake. Find the cause before trusting any bandwidth number from that node.
10. A bandwidth number from a link that is retransmitting cannot be trusted. A flap resets the counters when the link retrains, so a flapping port shows a clean error rate for the short window since its last flap. Count flaps first, fix them, then measure.
11. A ring all-reduce and one using NVLS report different busbw figures on the same healthy hardware because they move different amounts of data. A baseline that does not say which algorithm produced it will be compared against the wrong thing.
12. Repeat before you replace; a setup failure is not a hardware failure (record it as unassessed); quarantine, do not delete. For an exception, record who approved it, the risk, when it expires, and the compensating control.

### Worked exercises

**Exercise 1**

a. 256 x 0.01 = about 2.6, so two or three. 1,024 x 0.01 = about ten.
b. There is more hardware in each job, and a job fails when any one piece stops. The parts did not get worse.
c. Between one and two percent of each cluster (forty specific nodes). They passed ordinary health checks; only failure history across jobs found them, which depends on the node identities and baselines saved from day one.

**Exercise 2**

a. 400 / 8 = 50 GB/s. 391.87 / 8 = about 49 GB/s, which is 98 percent of line rate. That is a healthy pair.
b. 16 ranks: 2 x 15 / 16 = 1.875. 8 ranks: 2 x 7 / 8 = 1.75.
c. 56.25, 281.25, 365.63, and 370.31 GB/s. Bandwidth climbs with message size and then flattens; the flat part at the large sizes (1 GB and above) is the number that matters.
d. Zero on every line. `-c 1` turns on correctness checking, and a collective that is fast but wrong is worse than one that is slow.

**Exercise 3**

a. Yes. 392.4 / 400 = 98.1 percent and 391.8 / 400 = 98.0 percent, both within 5 percent.
b. 368.7 against about 370 is within 1 percent, well inside the 10 percent rule, so the network is not the bottleneck.
c. 310 / 400 = 77.5 percent, so about 22 percent below line rate (the chapter rounds a result like this to "20 percent low"). The rule of thumb says the link is retransmitting or the NIC's PCIe link is degraded, and the record points at one NIC or one cable. The first action is to rerun the same pair once: a single low number is a reason to rerun, and only a repeat on the same path makes that cable or port a suspect.
d. The 900 GB/s figure adds the two directions together. An all-reduce is bounded by one direction at a time, so the ceiling is 450 GB/s, and about 370 GB/s with the ring algorithm is roughly 80 percent of that.

**Exercise 4**

a. 2 + (4 x 2) + 1 + 3 hours + 10 minutes = 14 hours 10 minutes, which matches "about fourteen hours".
b. About 14 + 10 + 24 = about 48 hours.
c. Level 1: under 2.5 seconds, run on every boot. Level 2: under 10.5 minutes, the gate after a driver or firmware change. Level 3: under 35 minutes, the standard burn-in test. Level 4: under 2.25 hours, for first commissioning and for a GPU you suspect but cannot prove. These times are version-specific, so read them from the guide that matches your DCGM version.
d. A two-hour soak. The clock restarts after any repair, and the agreed duration must be clean and uninterrupted.

**Exercise 5**

a. GPU 5. A hardware thermal slowdown with a clock well below its neighbors is one of the reasons worth stopping for. GPUs 0 and 1 are held at the power cap at a stable clock, which is the part working as designed.
b. 0x40 plus 0x4: a hardware thermal slowdown and a software power cap active at the same time. The thermal slowdown is the part that needs action.
c. Not necessarily. GPUs downstream in the airflow path run hotter, so the difference may only reflect slot position. Compare the same slot across nodes: a node whose slot sits ten degrees above every other node's same slot is the one to open.
d. Six rounds for 64 nodes (64, 32, 16, 8, 4, 2, 1), which the chapter contrasts with testing 64 nodes one by one. By the same halving, 1,024 nodes need ten rounds.
e. Rerun. One low number is a reason to rerun, and only the same path being low on separate runs points at hardware. Before pulling anything, check which side reported the error, because a healthy node can look bad when its partner is broken.

### Hands-on lab

**Part A.** The script prints:

```text
mlx5_0 392.4 Gb/s = 49.05 GB/s, 98.1 % of line rate
mlx5_1 391.8 Gb/s = 48.98 GB/s, 98.0 % of line rate
diagnostic GPU 7 Fail ['GPU 7 had thermal violations during the test']
```

1. Yes, both NICs are within 5 percent of line rate.
2. GPU 7 failed the diagnostic test because of thermal violations; the memory test passed on the GPUs shown. A thermal reason points at cooling first, not at the GPU, so swapping the GPU is not the first move.
3. With 310.0 on `mlx5_1` the second line reads 77.5 percent of line rate. The record points at one NIC or one cable of that pair before any larger test is run. In a real record the verdict field would no longer be a pass.
4. There is no single right answer. A sound script treats a missing field or a test that never ran as unassessed, never as a pass.

**Part B.** Examples: the leaf switch snapshot says to investigate port p19 from both ends, because it gained errors and discards during the phase even though its link is up. The ECC comparison says GPU 3 is the one to watch or retest, because it gained 53 corrected errors during the run while GPU 0 did not change. The three-rules sample says: fix the setup and rerun after a skip, check cooling before the GPU after a thermal failure, and stop retesting and open the vendor's process after the same failure twice.

**Part C.** There is no fixed output. Commands 1 to 5 should return the counts, versions, and error totals of your golden settings snapshot, with no Xid lines. Command 6 writes the JSON record. Commands 7 to 10 print bandwidth tables whose healthy values come from your own baseline, and `all_reduce_perf` must show zero in its `#wrong` column. Check the DCGM JSON for unexpected skips before you count the node as passed.

</details>
