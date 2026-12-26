# Chapter 11 Worksheet: Cluster Orchestration and Job Scheduling

Chapter 11 comes in two parts: Chapter 11A, *Cluster Orchestration with Slurm and Kubernetes*, and Chapter 11B, *Job Scheduling: Placement, Fair Share, and Preemption*. Work through this after reading both. The exercises use the chapters' example cluster: the `hgx` pool (64 HGX B200 servers with 8 GPUs each, cabled as two scalable units of 32 servers), the `nvl` pool (four GB200 NVL72 racks, each with 18 compute trays of 4 GPUs), the `infer-h100` pool (eight HGX H100 servers), and the `infer-mi300x` pool (eight servers with 8 AMD Instinct MI300X GPUs each). Answers are at the end, hidden by default.

If you have read only one part, these are the items that draw on it:

| Part | Learning objectives | Check your understanding | Worked exercises | Hands-on lab |
| --- | --- | --- | --- | --- |
| Chapter 11A | 1 to 4 | 1, 3 to 10 | 1 | Part B steps 1 to 3, Part C step 1 |
| Chapter 11B | 5 to 7 | 2, 11, 12 | 2 to 5 | Part A, Part B steps 4 and 5, Part C step 2 |

## Learning objectives

After completing this worksheet you should be able to:

1. State the three decisions every scheduler makes and explain why gang scheduling and topology-aware placement matter on GPU clusters.
2. Compare Slurm, Kubernetes with a batch scheduler, and the two Slurm-on-Kubernetes designs, and choose among them for a given workload mix and team.
3. Read and adapt the Slurm files that describe GPUs, isolate jobs, define partitions, and take unhealthy nodes out of service.
4. Explain what the NVIDIA and AMD GPU operators install, when DRA is needed, and how MIG and MI300X partitioning differ.
5. Express a topology requirement for a multi-node job in Slurm (`--switches` on a tree topology, base blocks on a block topology) and in Kueue (required-topology and slice annotations).
6. Map one sharing policy (shares, tiers, scavenger work, preemption) onto Slurm, Kueue, and Volcano.
7. Use wait-time, free-capacity, and fair-share measurements to check a policy, and diagnose a pending job.

## Key terms

| Term | Definition |
| --- | --- |
| Gang scheduling | Allocating all of a job's resources at once, or none of them. |
| Topology-aware placement | Placing a job with the network in mind, so that GPUs that talk the most sit closest together. |
| Fair share | Balancing usage over time so that each account or kind of work receives its promised share and none starves the others. |
| GRES | Generic resource: Slurm's way of describing a countable node resource such as a GPU. |
| Partition (Slurm) | A named group of nodes with its own limits, chosen by users with `-p`. |
| cgroup device constraint | The `ConstrainDevices` setting that lets a job open only the device files of its own GPUs. |
| Prolog and epilog | Programs Slurm runs on each node of a job before it starts and after it ends; a failure drains the node. |
| Drain | A node state in which running jobs finish normally and no new jobs start. |
| GPU operator | A Kubernetes operator that installs and manages the node's GPU software stack as a set of DaemonSets through one custom resource. |
| Device plugin | The node component that advertises a count of GPUs to the Kubernetes scheduler and hands devices to containers. |
| Dynamic Resource Allocation (DRA) | A Kubernetes mechanism in which drivers publish devices with attributes and pods select them through claims. |
| MIG | Multi-Instance GPU: an NVIDIA feature that divides one physical GPU into as many as seven isolated instances. |
| Taint and toleration | A taint on a node repels pods; only pods with a matching toleration may be placed there. |
| ResourceFlavor | A Kueue object that names a set of nodes by label and lists the tolerations to add to admitted pods. |
| ClusterQueue and LocalQueue | A ClusterQueue holds quota per flavor; a LocalQueue in a namespace is where that namespace's jobs are submitted. |
| Cohort | A group of Kueue ClusterQueues that can borrow each other's unused quota. |
| QOS | A Slurm quality-of-service level that travels with a job and carries a priority, limits, and preemption rules. |
| Scavenger tier | A lowest-priority tier whose jobs run only on otherwise idle GPUs and are preempted first. |
| Base block | The smallest block in Slurm's block topology. In the example cluster, each NVL72 rack of 18 trays is one base block. |
| ComputeDomain | An NVIDIA DRA object that starts IMEX daemons so pods on different NVL72 trays can reach each other's GPU memory over NVLink. |

## Check your understanding

1. What are the three decisions every scheduler makes for each job? Which one makes GPU scheduling different from CPU scheduling, and why?
2. 64 GPUs are free and two 64-GPU jobs arrive together. Describe what a pod-at-a-time scheduler can do and why the result does not fix itself.
3. The chapter describes two designs for running Slurm on Kubernetes. What distinguishes them, and which one lets training and serving exchange capacity job by job?
4. In Slurm, what does the `Gres` setting in `slurm.conf` tell the controller and what does `gres.conf` tell `slurmd`? Why does the chapter copy node values from `slurmd -C`, and why does it set `RealMemory` slightly lower than reported?
5. Slurm sets `CUDA_VISIBLE_DEVICES` for each job. Why is that not enough on a shared node, and which setting closes the gap? How do you test it?
6. Explain the reasoning behind three partition choices: `OverSubscribe=EXCLUSIVE` on the training partitions, shared nodes on `infer`, and making the four-node `debug` partition the default.
7. Slurm offers three health hooks. What are they, what happens to the node and the job when a prolog fails, and why does the chapter prefer DRAIN to DOWN?
8. Name five things a GPU operator puts on a node. What two practical notes apply to a cluster that runs both the NVIDIA and the AMD operator?
9. What can a device plugin not express that DRA can? On the example cluster, what is DRA used for, and what stays with the device plugins?
10. Why does the cluster run Kueue on the training pools and Volcano on the inference pools, what enforces the boundary, and how do the two schedulers differ in what they do?
11. The 64-GPU job uses tensor parallelism of 8, pipeline parallelism of 2, and data parallelism of 4. What does each kind of parallelism need from the network, and what placement follows on the `hgx` pool and on the `nvl` pool?
12. In the chapter's Slurm priority settings, why does the QOS decide a job's tier while fair share only orders jobs inside it? What must a preemptible job do so that preemption costs little, in Slurm and in Kubernetes?

## Worked exercises

### Exercise 1: Counting the cluster

1. How many GPUs are in the `hgx` pool, and how many servers are in each scalable unit?
2. How many trays and GPUs are in the `nvl` pool?
3. An H100 server in the `all-1g.10gb` MIG layout advertises how many `nvidia.com/mig-1g.10gb` instances? How many across the four partitioned servers?
4. An MI300X has eight compute dies and in CPX mode each die appears as a logical GPU. How many `amd.com/cpx_nps4` partitions does one 8-GPU server advertise?
5. `slurmd -C` reports `CPUs=224` for an `hgx` node. Show that the `training` ClusterQueue's CPU quota of 14336 for the `b200` flavor matches the pool.

### Exercise 2: The price of a strict topology request

The `hgx` job script asks for eight servers with `--switches=1@2:00:00`.

1. Scalable unit 1 has six free servers and scalable unit 2 has five. How many servers are free in total? Does the job start? Why?
2. What does the `@2:00:00` part mean, which `slurm.conf` setting must be raised for it to take effect, and what happens if no scalable unit frees up in time?
3. Chapter 8's real requirement is two groups of four servers that each stay inside one scalable unit. Would the free servers in part 1 satisfy it? Which Kueue annotations express it?
4. `largest_free.sh` reports 6 idle nodes (48 GPUs) in `su1` and 3 idle nodes (24 GPUs) in `su2`. How many idle GPUs does the `hgx` pool have, what is the largest single-SU job that can start, and what happens to the 64-GPU job?

### Exercise 3: Spare trays on the NVL72 racks

On the `nvl` pool the job asks for 16 trays of four GPUs (`--nodes=16`, `--gpus-per-node=4`), and the partition uses the block topology.

1. Why does the whole job land inside one rack? Two racks each have eight free trays. Does the job start?
2. How many trays and GPUs does one such job leave free in its rack?
3. With one such job in each of the four racks, how many GPUs are left over, and what percentage of the pool is that?
4. How does the chapter use those leftover trays?

### Exercise 4: Billing weights and decay

The partitions charge GPU usage with `TRESBillingWeights` of 2.0 on `hgx` and `debug`, 2.5 on `nvl`, and 1.0 on `infer`. `PriorityDecayHalfLife` is seven days.

1. An 8-GPU evaluation runs for three hours on B200s in the `hgx` partition. How many billing units does it cost the `experiments` account?
2. The same job runs on H100s in the `infer` partition. How many units? What does the comparison suggest about where to steer evaluations?
3. The same job runs on the `nvl` partition. How many units?
4. With a seven-day half-life, how much does a GPU-hour used one week ago count compared with one used today?

### Exercise 5: Shares, weights, and a model that does not fit

1. The accounts have `Fairshare` values of 50 (`pretrain`), 30 (`posttrain`), 20 (`experiments`), and 1 (`batch-infer`). When every kind of work has jobs waiting, roughly what share of GPU-hours do the first three receive?
2. `PriorityWeightQOS` is 100000 and `PriorityWeightFairshare` is 10000. What is the ratio, and what does it guarantee about a `quick` job versus a `normal` job?
3. The Volcano queues have weights of 19 (`serving`) and 1 (`batch-infer`). What share of the inference GPUs does batch inference deserve?
4. DeepSeek-V3 has 671 billion parameters with FP8 weights. An HGX H100 server has eight 80 GB GPUs. Show why one replica needs two servers. In the DynamoGraphDeployment, the container asks for 8 GPUs and `nodeCount` is 2. What tensor-parallel size must be passed to the engine?
5. A model's checkpoint takes three minutes to write. Is the `scavenger` QOS `GraceTime=300` long enough? What is the Kubernetes default grace period, and what value does the chapter recommend for preemptible training pods?

## Hands-on lab

The lab has three parts. Part A needs only Python 3 and Bash. Parts B and C need access to a Slurm cluster and a Kubernetes cluster with GPUs; adapt node and partition names to your own system. Record what you observe; apart from Part A, no expected results are given because they depend on your cluster.

**Part A: read wait times with `queue_wait.py` (no cluster needed)**

[`code/slurm/queue_wait.py`](code/slurm/queue_wait.py) runs `sacct` and `squeue` itself, so on a login node you start it with no arguments. To try it without a cluster, put two stand-in commands with those names in an empty folder. They print practice records (made up for this worksheet, not taken from a real cluster) in the form the script asks for, with times in seconds since the epoch. The times are counted back from now, because the script only looks at jobs that started in the last seven days. `ago 300` means 30.0 hours ago.

Save this as `sacct`:

```bash
#!/bin/bash
# Practice stand-in for sacct. Prints Account|AllocTRES|Submit|Start,
# with times in seconds since the epoch, as queue_wait.py asks for them.
now=$(date +%s)
ago() { echo $(( now - $1 * 360 )); }    # $1 is in tenths of an hour
echo "experiments|billing=16,cpu=128,gres/gpu=8,mem=1024000M,node=1|$(ago 300)|$(ago 295)"
echo "experiments|billing=8,cpu=64,gres/gpu=4,mem=512000M,node=1|$(ago 280)|$(ago 260)"
echo "experiments|billing=4,cpu=32,gres/gpu=2,mem=256000M,node=1|$(ago 200)|$(ago 190)"
echo "pretrain|billing=128,cpu=1024,gres/gpu=64,mem=8192000M,node=8|$(ago 600)|$(ago 480)"
echo "pretrain|billing=128,cpu=1024,gres/gpu=64,mem=8192000M,node=8|$(ago 160)|$(ago 120)"
echo "pretrain|billing=1024,cpu=8192,gres/gpu:b200=512,mem=65536000M,node=64|$(ago 1000)|$(ago 520)"
echo "experiments|cpu=8,mem=64000M,node=1|$(ago 300)|$(ago 299)"
echo "batch-infer|billing=2,cpu=32,gres/gpu=2,mem=256000M,node=1|$(ago 300)|Unknown"
echo "posttrain|billing=32,cpu=256,gres/gpu=16,mem=2048000M,node=2|$(ago 2000)|$(ago 1950)"
```

Save this as `squeue`:

```bash
#!/bin/bash
# Practice stand-in for squeue. Prints Account|tres-alloc|EligibleTime|PriorityLong|Reason
# for pending jobs, with times in seconds since the epoch.
now=$(date +%s)
ago() { echo $(( now - $1 * 360 )); }    # $1 is in tenths of an hour
echo "pretrain|cpu=1024,gres/gpu=64,node=8|$(ago 60)|152340|Resources"
echo "pretrain|cpu=1024,gres/gpu=64,node=8|$(ago 30)|150210|Priority"
echo "experiments|cpu=128,gres/gpu=8,node=1|$(ago 100)|0|JobHeldUser"
echo "batch-infer|cpu=32,gres/gpu=2,node=1|$(ago 10)|900|Dependency"
echo "batch-infer|cpu=32,gres/gpu=2,node=1|$(ago 20)|880|Priority"
```

1. Before running anything, read the script and predict which of the nine `sacct` records are skipped and why, which size band each remaining job falls into, and the wait in hours of each.
2. Predict the p50 and p90 that the script will print for each account and band. Work out which element it takes for p90 from a sorted list of only two or three values.
3. Predict which of the five pending jobs are counted, and what the `pending` and `oldest_eligible_h` columns will show.
4. Run the following from the folder that holds the two stand-ins, with the path to your copy of the script, and compare the output with your predictions:

   ```console
   $ chmod +x sacct squeue
   $ PATH="$PWD:$PATH" python3 /path/to/queue_wait.py
   ```

5. The chapter suggests adding `--duplicates` to the script's `sacct` command. What does that change?

**Part B: Slurm checks (cluster needed)**

1. On a compute node, run `slurmd -C` as in [`code/slurm/slurmd-show-hardware.console.txt`](code/slurm/slurmd-show-hardware.console.txt). Compare the sockets, cores, threads, memory, and `Gres` with the node's line in `slurm.conf`. Then run `slurmd -G` as in [`code/slurm/slurmd-show-gres.console.txt`](code/slurm/slurmd-show-gres.console.txt) and note which cores are nearest each GPU.
2. Run the isolation test from [`code/slurm/srun-gpu-isolation-test.console.txt`](code/slurm/srun-gpu-isolation-test.console.txt) on a shared node. Count the GPUs it lists.
3. Read [`code/slurm/10-gpu-health.sh`](code/slurm/10-gpu-health.sh). For one of your node types, write down the expected GPU count and the command the script uses to count uncorrectable errors.
4. Adapt the domain list at the bottom of [`code/slurm/largest_free.sh`](code/slurm/largest_free.sh) to your own partitions and switch groups, run it, and find the largest job that could start right now inside one network domain.
5. Pick a pending job and run the four commands in [`code/slurm/pending-job-investigation.console.txt`](code/slurm/pending-job-investigation.console.txt) with its job ID.

**Part C: Kubernetes checks (cluster needed)**

1. Run the allocatable-resources check from [`code/kubernetes/kubectl-node-allocatable.console.txt`](code/kubernetes/kubectl-node-allocatable.console.txt) on one of your GPU nodes.
2. If you run Kueue, use the three commands in [`code/kubernetes/pending-workload-investigation.console.txt`](code/kubernetes/pending-workload-investigation.console.txt) on a workload that has not been admitted.

Questions to answer in your lab notes:

- In Part B step 2, how many GPUs did the job see? What would the chapter expect with and without `ConstrainDevices`?
- In Part B step 4, is the largest single-domain job smaller than your total idle GPU count? What does the chapter suggest if that pattern persists?
- In Part B step 5, what was the pending reason, and which follow-up check does the chapter's table point to?
- In Part C, which resource names did the node advertise, and what did the workload's conditions and events say about why it was not admitted?

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Who gets GPUs (quotas and fair share), when a job runs (priority order, filling gaps, preemption), and where a job lands. The third is what makes GPU scheduling different: a distributed job needs all of its GPUs at once and needs them close together on the network, because NVLink inside a domain is far faster than the scale-out network and traffic across the spine competes with other jobs.
2. It may give each job 32 GPUs. Neither job can start, and neither releases its GPUs, because each is waiting for GPUs the other holds. All 64 GPUs sit idle until an operator notices. Gang scheduling prevents this by allocating all of a job's resources at once or none.
3. They differ in who schedules the Kubernetes workloads that share the cluster. In the two-scheduler design, the Kubernetes scheduler places ordinary pods and Slurm places Slurm jobs on separate sets of nodes; capacity moves only when the operator adds or removes Slurm worker pods after draining them. In the one-scheduler design, a bridge turns each pod into a placeholder Slurm job, so Slurm schedules everything against the same priorities and fair-share accounts, and capacity moves between training and serving job by job.
4. `Gres` in `slurm.conf` tells the controller how many GPUs of each type every node has. `gres.conf` tells `slurmd` which device files those GPUs are and which CPU cores sit closest to each; with autodetection `slurmd` fills in those details itself. Copying sockets and cores from `slurmd -C` matters because autodetection records GPU affinity in terms of sockets, and if the configured layout does not match the hardware Slurm drains the node with an INVALID_REG state. `RealMemory` is set a little below the reported value because Slurm drains a node that registers with less memory than its configuration claims.
5. The variable is only a convention; a program can ignore it, and `nvidia-smi` does, so nothing stops one job from using another job's GPUs. `ConstrainDevices=yes` in `cgroup.conf` (switched on by the `ProctrackType` and `TaskPlugin` settings) puts each job in a cgroup that can open only its own GPU device files. Test with a two-GPU job that runs `nvidia-smi -L`: it should list two GPUs, not all eight.
6. Whole nodes for training because two training jobs sharing a server would compete for its network cards, and a 7-GPU job would strand one GPU almost nobody can use. Shared nodes on `infer` because batch inference and evaluation jobs often need only one or two GPUs. Dedicated debug nodes because a debug job that waits behind a week-long run is useless; it is the default so a job submitted without `-p` lands there, and its one-hour limit stops a forgotten job from holding GPUs for a week.
7. A prolog (before the job, on each node), an epilog (after the job), and a health check program on a fixed interval. A failing prolog or epilog drains the node; a failed prolog also puts a batch job back in the queue, held by default until an administrator releases it unless `nohold_on_prolog_fail` is set, in which case it waits for healthy nodes. Draining lets running jobs finish and only stops new ones, while setting a node DOWN kills its running jobs.
8. Any five of: a kernel driver, a way to pass GPU devices into containers, a device plugin that advertises GPUs to the scheduler, hardware discovery and GPU labels, a metrics exporter, a partitioning manager, and a validator. With both vendors: both charts install Node Feature Discovery by default and a cluster should run only one copy (the chapter lets the NVIDIA chart install it and turns it off in the AMD chart); and neither GPU operator manages the RDMA network cards, for which each vendor ships a separate network operator.
9. A device plugin reports only a count; a pod cannot ask for a GPU with at least a given amount of memory or for two partitions of the same physical GPU. DRA publishes devices with attributes and selects them through claims. The example cluster keeps device plugins for GPU allocation everywhere and uses DRA only for ComputeDomains on the NVL72 racks, with the DRA driver's own GPU allocation turned off.
10. Two schedulers must never place pods on the same GPUs, so each pool gets exactly one. Node taints enforce it: `workload=train` on the training pools and `workload=serve` on the inference pools. Kueue adds the training toleration only to workloads it has admitted; serving pods carry the serve toleration and use Volcano. Kueue does not replace the Kubernetes scheduler: it decides when a workload may start, holding it until there is quota for all of it, then lets the default scheduler place the pods. Volcano is a complete scheduler that replaces the default one for pods that opt in and schedules pods in groups against weighted queues.
11. Tensor parallelism exchanges data on every layer, so its eight GPUs must share NVLink. Data parallelism all-reduces gradients across the four replicas of each pipeline stage, so those four servers should share a leaf tier. Pipeline parallelism passes only activations between its two stages, which can cross the spine. On `hgx` that means eight whole servers, ideally in one scalable unit and at least in two groups of four that each stay inside one. On `nvl` it means 16 trays in one NVL72 rack, where every kind of parallelism runs over NVLink.
12. `PriorityWeightQOS` is ten times `PriorityWeightFairshare`, so a job in a higher QOS is always ahead of one in a lower QOS, and fair share only decides the order among jobs in the same tier. To be cheap to preempt, a job must be able to resume: Slurm sends SIGTERM, waits for the grace time, then kills what is left and requeues the job, which restarts from the top of its script. Training jobs save a checkpoint on SIGTERM and reload it; batch inference renames each shard's output into place only when it is complete, and skips the shards whose output already exists. In Kubernetes the kubelet sends SIGTERM and waits `terminationGracePeriodSeconds`, which defaults to only 30 seconds, so preemptible training pods need a longer value.

### Exercise 1

1. 64 × 8 = 512 GPUs; 32 servers per scalable unit.
2. 4 × 18 = 72 trays; 72 × 4 = 288 GPUs.
3. Seven instances on each of eight GPUs: 7 × 8 = 56 per server, and 4 × 56 = 224 across the four partitioned servers.
4. 8 dies × 8 GPUs = 64.
5. 64 nodes × 224 CPUs = 14,336.

### Exercise 2

1. 6 + 5 = 11 free servers. The job does not start, because no single scalable unit has eight free servers and the request asks for all eight under one switch.
2. It is how long the job is willing to wait for that placement: two hours. Slurm caps the wait at `max_switch_wait`, which is five minutes by default, so the chapter raises it to 7200 seconds. If no scalable unit frees up in time, Slurm places the job wherever it fits.
3. Yes: one group of four fits in the six free servers of the first unit and the other in the five free servers of the second. Slurm's tree topology cannot express this, but Kueue can, with `podset-slice-required-topology: gpucluster.io/su` and `podset-slice-size: "4"` in place of the required-topology annotation. The groups line up with the pipeline stages because each pod uses its Kubernetes completion index as its `torchrun` node rank (`--node-rank=$(JOB_COMPLETION_INDEX)` with the static rendezvous backend), so pods 0 to 3 run one stage and pods 4 to 7 run the other.
4. 48 + 24 = 72 idle GPUs. The largest single-SU job that can start is 48 GPUs, so the 64-GPU job that asks for one SU waits. If the pattern persists, small jobs are fragmenting the scalable units and a reservation that keeps one unit whole for large jobs is worth considering.

### Exercise 3

1. Each NVL72 rack is a base block of 18 trays, and Slurm looks for 16 available trays within one base block, so all 16 land in the same rack. With eight free trays in each of two racks, the pool has 64 idle GPUs, but the job waits until one rack has room for all 16 trays.
2. 18 − 16 = 2 trays, which is 2 × 4 = 8 GPUs.
3. 4 × 8 = 32 GPUs. 32 ÷ 288 ≈ 11% of the pool.
4. As spares. When a tray fails, the job restarts on 16 healthy trays in the same rack instead of waiting for a repair, and small debug jobs can borrow the spare trays in the meantime.

### Exercise 4

1. 8 GPUs × 3 hours × 2.0 = 48 units.
2. 8 × 3 × 1.0 = 24 units. Steering evaluations to the H100s stretches the experiments share twice as far.
3. 8 × 3 × 2.5 = 60 units.
4. Half as much.

### Exercise 5

1. About half for pre-training, 30% for post-training, and 20% for experiments. When one kind of work is idle, the others divide its GPUs.
2. 100000 ÷ 10000 = 10. A quick job is always ahead of a normal job in the queue, whatever the fair-share standing of their accounts.
3. 1 ÷ (19 + 1) = 5%.
4. The FP8 weights alone take at least 671 GB, and one server has 8 × 80 = 640 GB of GPU memory, so one server is not enough. The GPU count in the container is per server and `nodeCount` multiplies it: 8 × 2 = 16, so the tensor-parallel size must be 16.
5. Yes: 300 seconds is five minutes, which covers a three-minute save. The Kubernetes default is 30 seconds, and the chapter recommends `terminationGracePeriodSeconds: 300` or more for preemptible training pods.

### Hands-on lab

Part A:

- Three `sacct` records are skipped. The CPU-only record has no GPU entry, so `gpu_band` returns nothing. The `batch-infer` record has a start of `Unknown`, which is not a number, so the job never started. The `posttrain` job started 195 hours ago, which is outside the seven-day window of 168 hours.
- `experiments`: the three jobs (8, 4, and 2 GPUs) fall in the 1-8 band, with waits of 0.5, 2.0, and 1.0 hours. `pretrain`: the two 64-GPU jobs fall in the 9-64 band, with waits of 12.0 and 4.0 hours. The 512-GPU record has no `gres/gpu` total, only `gres/gpu:b200=512`, so the function adds up the typed counts and puts it in the 257+ band, with a wait of 48.0 hours.
- p50 is the median: 1.0 for `experiments` 1-8, (4.0 + 12.0) / 2 = 8.0 for `pretrain` 9-64, and 48.0 for `pretrain` 257+. For p90 the script takes the element at index `ceil(0.9 * n) - 1` of the sorted list. With three values that is index 2, and with two values index 1, so p90 is the largest value in both: 2.0 and 12.0. The lesson: with very few jobs in a band, p90 is simply the worst case.
- Three of the five pending jobs are counted. The held `experiments` job has a priority of 0 and the reason `JobHeldUser`, and one `batch-infer` job waits for a dependency. Neither is waiting for the scheduler. That leaves two `pretrain` jobs in the 9-64 band, the older eligible for 6.0 hours, and one `batch-infer` job in the 1-8 band, eligible for 2.0 hours. No `batch-infer` job started, so its p50 and p90 are dashes.
- The script prints:

  ```text
  account GPUs started p50_h p90_h pending oldest_eligible_h
  batch-infer 1-8 0 - - 1 2.0
  experiments 1-8 3 1.0 2.0 0 -
  pretrain 9-64 2 8.0 12.0 2 6.0
  pretrain 257+ 1 48.0 48.0 0 -
  ```

- `--duplicates` counts every run of a requeued job separately, not only its last.

Parts B and C depend on your cluster. Check your reasoning against the chapter:

- With `ConstrainDevices`, a two-GPU job lists two GPUs. Without it, the same command lists every GPU on the node.
- Idle nodes scattered across network domains do not help a job that asks for one domain. If the largest single-domain job stays well below the idle total, consider a reservation that keeps one domain whole for large jobs.
- The chapter's table of pending reasons maps each reason to a check: `Priority` to `sprio` and `sshare`, `Resources` to `squeue --start` and the job's topology request, `AssocGrpGRES` and `QOSGrpGRES` to the account or QOS limits in `sacctmgr`, `ReqNodeNotAvail` to `sinfo -R`, and `Dependency` to `scontrol show job`.
- On Kubernetes, the conditions and events at the end of `kubectl describe workload` say why a workload was not admitted, such as insufficient quota in a flavor or no topology domain large enough, and the ClusterQueue view shows quota in use and borrowed across the cohort.

</details>
