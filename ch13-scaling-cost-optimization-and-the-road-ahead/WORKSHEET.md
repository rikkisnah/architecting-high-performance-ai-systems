# Chapter 13 worksheet: Scaling, Cost Optimization, and the Road Ahead

Use this worksheet after reading the chapter. The numbers refer to the chapter's illustrative cluster: 64 servers with 8 GPUs each, 512 GPUs in all. Every input is an assumption stated in the chapter, not a price quote. Answers are at the end, hidden until you open them.

## Learning objectives

After completing this worksheet you should be able to:

- Compute the all-in cost of a GPU-hour from hardware, power, and support
- Explain the three losses between a paid hour and a useful hour, and compute the cost per useful hour
- Compare job sizes by run time and run cost, and price a day saved
- Compute the break-even held share for owning against a rental price
- Predict how power, failures, checkpoint loss, and per-GPU bandwidth change when a cluster grows or spans sites
- Explain why the slow layers of a data center set the pace of every upgrade
- Draft a roadmap in which each decision names its evidence

## Key terms

| Term | Definition |
|---|---|
| Paid GPU-hour | The all-in cost of one GPU-hour that exists, whether or not a job uses it |
| PUE | Power usage effectiveness: total facility power divided by IT power |
| Support allowance | A planning figure for operators, vendor contracts, and spares; the chapter uses a tenth of the hardware price per year |
| Availability | The share of paid hours in which a node is not down, in repair, or drained |
| Occupancy | The share of healthy hours in which a job is actually running on the node |
| Job efficiency | The share of a running job's time spent computing, not waiting for data or saving a checkpoint |
| Useful share | Availability x occupancy x job efficiency: the share of paid hours that become training progress |
| Cost per useful GPU-hour | The paid GPU-hour divided by the useful share |
| MFU | Model FLOPs utilization: the model's required floating-point operations per second divided by the hardware's peak |
| Scaling efficiency | The share of ideal speedup a job keeps as it grows; it falls because communication takes more of each step |
| Held share | Availability x occupancy: the share of paid hours during which a job holds the GPU |
| Break-even held share | The held share above which owning is cheaper than renting at a given price: paid GPU-hour divided by rental price |
| Spot (preemptible) capacity | Spare capacity at the lowest price that the provider can take back on short notice |
| Scale up | Growing inside one NVLink domain |
| Scale out | Adding racks on the cluster fabric |
| Scale across | Adding sites joined by a wide-area link |
| DiLoCo | A family of training methods in which workers train locally for many steps and share updates far less often |
| Layer lifespan | The planning life of each layer of a cluster, from the building (decades) down to drivers and libraries (months) |

## Check your understanding

1. What three costs make up the price of a GPU-hour that exists? Which is largest in the chapter's model, and which is smallest?
2. The chapter's cost model leaves out two lines on purpose. Which are they, and when should you add them back?
3. Name the three losses between a paid hour and a useful hour, and say which earlier part of the book addresses each.
4. In the recovery waterfall, the storage fixes get the largest step. Why should you not conclude that storage "matters most"?
5. Why is the utilization figure from `nvidia-smi` a poor measure of efficiency, and what do MFU and the DCGM activity fields add?
6. Why does a run on more GPUs cost more in total even though it finishes sooner?
7. State the rule of thumb for adding GPUs to a job in your own words.
8. Why is job efficiency left out of the own-versus-rent comparison?
9. Why do fast checkpoints make spot capacity more usable?
10. Three lessons come out of the fourfold-expansion table. What are they?
11. When one training job spans two sites, is delay or bandwidth the bigger problem? Explain using the chapter's figures.
12. Why does the chapter advise spending design effort on power and cooling instead of trying to predict the next GPU, and what yardstick should a pilot of new hardware use?

## Worked exercises

### Exercise 1: Price a GPU-hour

Assume $350,000 per 8-GPU server, a five-year life, an 8 kW average draw, a PUE of 1.3, $0.08 per kWh, and a support allowance of 10 percent of the hardware price per year.

a. Compute the hardware, power, and support cost per GPU-hour, and their total.
b. Compute the yearly cost of 512 GPUs.
c. What share of the total is not hardware? What share is power?

### Exercise 2: Cost per useful hour

Before the fixes: availability 88 percent, occupancy 70 percent, job efficiency 57.3 percent. After: 95 percent, 88 percent, 94.6 percent.

a. Compute the useful share before and after.
b. Compute the cost per useful hour before and after, using the $1.60 paid hour.
c. By what factor did the useful work per dollar grow?

### Exercise 3: Right-size a run

A run needs 330,000 GPU-hours of perfect-efficiency work. Assume scaling efficiency of 90 percent at 512 GPUs, 83 percent at 1,024, and 74 percent at 2,048. Days to finish = ideal GPU-hours / efficiency / GPUs / 24. Run cost = ideal GPU-hours / efficiency x price per GPU-hour.

a. Compute days and cost at 512 and at 1,024 GPUs, using $1.60.
b. Compute the price of each day saved by moving from 512 to 1,024 GPUs.
c. Compute days at 2,048 GPUs and the cost increase against 512 GPUs in percent.

### Exercise 4: Own or rent

Compare owning at $1.60 per paid hour with renting at $4.00 on demand or $2.80 reserved.

a. Compute the held share before the fixes (availability 88 percent, occupancy 70 percent) and after (95 percent, 88 percent).
b. Compute the owned cost per held hour in each case.
c. Compute the break-even held share against each rental price.
d. Before the fixes, was owning cheaper than the reserved price? By how much?

### Exercise 5: Four times the size, and two sites

The expansion goes from 64 to 256 servers. Nameplate power is 10.2 kW per server and PUE is 1.3. The job fails every 16 hours at 512 GPUs, and failures scale with GPU count. A single-writer checkpoint stalls for 121.3 seconds; a snapshot with background write stalls for 1 second. Use Young's formula, interval = sqrt(2 x C x M), and loss = C / interval + interval / (2 x M).

a. Compute IT power and facility power for 256 servers.
b. Compute the job's mean time between failures at 2,048 GPUs.
c. Compute the checkpoint loss at the best interval for both checkpoint methods at 2,048 GPUs.
d. An 800 Gb/s link joins two sites and 512 GPUs share it. Compute the bandwidth per GPU in GB/s, and the ratio to the 50 GB/s each GPU gets from its own 400 Gb/s NIC.

## Hands-on lab

The lab uses the files in [`code/`](code/) and needs only Python 3.

### Part A: Reproduce the chapter's numbers

1. From inside `code/`, run `python3 gpu_hour_cost.py` and compare the three lines with the output the chapter prints.
2. Run `python3 cost_math.py`. Find the cost stack, the four recovery steps, the five job sizes, the two break-even shares, and the two expansion rows.
3. Run `python3 -m unittest -v test_cost_math` and confirm that all tests pass.

### Part B: Change the order of the fixes

The chapter says that a different order of fixes changes the size of each step but not the total. Check it.

1. `recovery_steps()` in `cost_math.py` applies storage first, then availability, then scheduling. Predict what happens to the storage step if scheduling is applied first.
2. In a Python session inside `code/`, compute the cost per useful hour for this order instead: start, then occupancy 0.70 to 0.88, then availability 0.88 to 0.95, then job efficiency from before to after. Use `cm.cost_per_useful_hour(a * o * j)` with `cm.job_efficiency_before()` and `cm.job_efficiency_after()`.
3. Record the four values and the size of each step. Compare with the original order.

### Part C: Change one assumption

1. Predict how much the paid GPU-hour changes if PUE rises from 1.3 to 1.5.
2. In a copy of `cost_math.py`, set `PUE = 1.5` and run it. Record the power line and the paid GPU-hour.
3. Decide whether a PUE improvement or an occupancy improvement of a few points is worth more for this cluster, and say why.
4. Now put in your own numbers: your server price, life, power draw, power price, and rental quotes. Which side of the break-even are you on?

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Hardware spread over its useful life (including its share of network, storage, racks, and installation), power and cooling, and people and support. Hardware is largest at $1.00, support is second at $0.50, and power is smallest at $0.10, under 7 percent of the total.
2. The cost of capital and the cost of space (colocation or your own building). Add them if you borrow to buy or pay rent for the floor. In the outside analysis the chapter cites, the two add about $0.72 per GPU-hour.
3. Availability (acceptance and observability, Chapters 10 and 12), occupancy (scheduling, Chapter 11), and job efficiency (storage and checkpoints, Chapter 7).
4. The step sizes depend on the order in which the fixes are applied. Storage was applied first, so it gets the biggest step; apply the scheduler first and its step grows while the storage step shrinks. Only the total is fixed. The real lesson is that all of these losses were invisible on the invoice until the cost was divided by useful hours.
5. It only says that a kernel was running during the sample period, not how much of the GPU's arithmetic was used. MFU compares the model's required floating-point operations per second with the hardware's peak, and DCGM's SM-active and tensor-pipe-active fields measure how much of the GPU was working. The Llama 3 team reported 38 to 43 percent MFU, so busy and efficient are different things.
6. Scaling is never perfect. Each extra GPU adds communication, and the share of time spent communicating grows with job size, so the job burns more total GPU-hours for the same work.
7. Keep adding GPUs only while the value of the days saved exceeds the extra dollars. If a day of delay costs less than the price per day saved, run smaller and give the freed GPUs to another job.
8. Storage stalls and checkpoint freezes come from the team's own software, so they follow the job to any provider and cost the same share there. The comparison uses only the losses that owning adds: availability and occupancy.
9. Spot capacity can be taken back on short notice (two minutes on the two providers named). A job that snapshots in a second and writes in the background loses little when that happens; a job that freezes for two minutes per checkpoint loses far more.
10. Power is the first wall (four times the servers need four times the megawatts, so confirm power and cooling before ordering). Failures become routine (mean time between failures falls from 16 hours to 4). Efficiency drops (scaling efficiency of a full-size job falls from 90 to 74 percent).
11. Bandwidth. A step takes seconds, so a 1 ms round trip over 100 km is well under 0.1 percent of it. But each GPU falls from 50 GB/s on the cluster fabric to about 0.2 GB/s on the shared site link, roughly 250 times less, which is why the research methods communicate much less often.
12. Generations now arrive yearly, while the building and its power feed last decades and the cooling plant more than ten years, so the slow layers set the pace of every upgrade. A pilot should compare the cost of a result, not the price of a GPU-hour: paid cost per hour, divided by useful share, multiplied by the hours the job needs.

### Worked exercises

**Exercise 1**

a. Hardware: 350,000 / 8 / (5 x 8,760) = $1.00. Power: 8.0 x 1.3 x 0.08 / 8 = $0.10. Support: 350,000 x 0.10 / 8,760 / 8 = $0.50. Total: $1.60.
b. 512 x 8,760 x $1.60 = about $7.2 million. The model script reports $7.19 million because it carries the unrounded hourly figure.
c. About 38 percent is not hardware (more than a third). Power is about 6.5 percent.

**Exercise 2**

a. Before: 0.88 x 0.70 x 0.573 = 0.353, or 35.3 percent. After: 0.95 x 0.88 x 0.946 = 0.791, or 79.1 percent.
b. Before: $4.54. After: $2.03. The script divides the unrounded paid hour by the unrounded share; dividing the rounded $1.60 by the rounded shares gives $4.53 and $2.02, one cent lower.
c. 79.1 / 35.3 = about 2.2 times the useful work for the same bill.

**Exercise 3**

a. 512 GPUs: 330,000 / 0.90 = 366,667 GPU-hours; / 512 / 24 = 29.8 days; cost about $587,000 at $1.60 (the script reports $588 k because it uses the unrounded hourly cost). 1,024 GPUs: 330,000 / 0.83 = 397,590 GPU-hours; / 1,024 / 24 = 16.2 days; cost about $636,000 ($637 k in the script).
b. Days saved: 29.8 - 16.2 = 13.7 (the chapter rounds to 14). Extra cost: about $49,500. Price per day saved: about $3,600.
c. 330,000 / 0.74 / 2,048 / 24 = 9.1 days. Cost ratio = 0.90 / 0.74 = 1.216, so about 22 percent more than at 512 GPUs.

**Exercise 4**

a. Before: 0.88 x 0.70 = 61.6 percent. After: 0.95 x 0.88 = 83.6 percent.
b. Before: 1.60 / 0.616 = $2.60. After: 1.60 / 0.836 = $1.92 (the script's unrounded figure; the rounded inputs give $1.91).
c. On demand: 1.60 / 4.00 = 40 percent. Reserved: 1.60 / 2.80 = 57 percent.
d. Yes, but only just: $2.60 against $2.80, a margin of about $0.20 per held hour. It already beat on-demand rental by a wide margin.

**Exercise 5**

a. IT power: 256 x 10.2 kW = 2.61 MW. Facility power: 2.61 x 1.3 = 3.39 MW.
b. 16 hours x 512 / 2,048 = 4 hours.
c. M = 4 x 3,600 = 14,400 s. Single writer: interval = sqrt(2 x 121.3 x 14,400) = 1,869 s; loss = 121.3 / 1,869 + 1,869 / 28,800 = 0.065 + 0.065 = 13.0 percent. Snapshot: interval = sqrt(2 x 1 x 14,400) = 170 s; loss = 1 / 170 + 170 / 28,800 = 1.2 percent.
d. 800 Gb/s = 100 GB/s. Shared by 512 GPUs: 0.195 GB/s, about 0.2 GB/s. Ratio: 50 / 0.195 = 256, which the chapter describes as about 250 times.

### Hands-on lab

**Part A.** `gpu_hour_cost.py` prints:

```console
paid $1.60
before 35.3% useful, $4.54
after  79.1% useful, $2.03
```

`cost_math.py` prints, among other lines:

```text
capex 1.00  power 0.10  ops 0.50  paid GPU-hour 1.60
annual cluster cost  $7.19 M
recovery step Start                                         useful 35.3%  $4.54
recovery step Chapter 7: storage fixes                      useful 58.3%  $2.75
recovery step Chapters 10, 12: accept and repair            useful 62.9%  $2.55
recovery step Chapter 11: scheduling                        useful 79.1%  $2.03
  512 GPUs  eff 90%    29.8 days  $588 k  (+0% vs 512)
 1024 GPUs  eff 83%    16.2 days  $637 k  (+8% vs 512)
 2048 GPUs  eff 74%     9.1 days  $715 k  (+22% vs 512)
on-demand $4.00  own wins above 40% held
reserved  $2.80  own wins above 57% held
```

The test run reports 12 tests, all passing.

**Part B.** With scheduling first, then availability, then storage, the four values are $4.54, $3.61, $3.34, and $2.03. The steps are about $0.93 for scheduling, $0.27 for availability, and $1.32 for storage. In the original order they were $1.79 for storage, $0.20 for availability, and $0.52 for scheduling. The start and the end are identical; the credit moves toward whichever fix is applied first, because each fix multiplies a share that the earlier fixes have already improved.

**Part C.** Power is PUE times a fixed amount, so it rises by 1.5 / 1.3: from $0.10 to $0.12. The paid GPU-hour rises from $1.60 to $1.62. That is about 1 percent, because power is the smallest part of the stack. Occupancy divides the whole $1.60, so a few points of occupancy move the cost per useful hour by a few percent, which is more than the PUE change. Step 4 has no fixed answer: it depends on your inputs.

</details>
