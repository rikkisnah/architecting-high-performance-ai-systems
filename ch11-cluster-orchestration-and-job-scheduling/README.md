# Chapter 11: Cluster Orchestration and Job Scheduling

This chapter comes in two parts, and this folder covers both:

- **Chapter 11A: Cluster Orchestration with Slurm and Kubernetes** (choosing a control plane and configuring the cluster)
- **Chapter 11B: Job Scheduling: Placement, Fair Share, and Preemption** (placing jobs, sharing the cluster, and debugging the queue)

## Summary

A validated cluster does useful work only when jobs land on it. Chapter 11A is about the software that puts them there. It compares the two control planes that dominate GPU clusters, Slurm and Kubernetes, and the hybrids that run Slurm on Kubernetes, and it introduces the three decisions every scheduler makes: who gets GPUs, when a job runs, and where it lands. It then configures one example cluster with four pools (HGX B200 servers, GB200 NVL72 racks, H100 servers, and MI300X servers) twice. On the Slurm side it sets up GPU discovery, isolation, partitions, containers, and health checks. On the Kubernetes side it installs the NVIDIA and AMD GPU operators, partitions the inference GPUs, and gives each pool one batch scheduler, Kueue or Volcano.

Chapter 11B takes the three decisions one at a time on that cluster. A distributed job needs all of its GPUs at once, and a job placed across the wrong network boundary loses much of its speed, so the chapter starts with gang scheduling and topology-aware placement, for a 64-GPU training job and for an inference replica that spans two servers. It then expresses one sharing policy (fair share, QOS tiers, a scavenger tier, and preemption) in Slurm, Kueue, and Volcano. It ends with scripts and a runbook for checking that the policy works and for finding out why a job is pending.

## What you will learn

Chapter 11A:

- The three decisions every scheduler makes, and why gang scheduling and topology-aware placement set GPU scheduling apart.
- How Slurm, Kubernetes with a batch scheduler, and Slurm-on-Kubernetes hybrids compare, and how to choose among them.
- How to describe GPUs to Slurm, confine jobs with cgroups, define partitions, run jobs in containers, and keep unhealthy nodes out of the queue.
- What the NVIDIA and AMD GPU operators install, how device plugins differ from DRA, and how to partition GPUs with MIG and AMD's Device Config Manager.

Chapter 11B:

- How to place a 64-GPU training job on a switch tree and on NVL72 racks with Slurm and with Kueue, and how to gang-schedule a multi-node inference replica.
- How to express one sharing policy (fair share, QOS tiers, a scavenger tier, preemption) in Slurm, Kueue, and Volcano.
- How to measure queue wait, the largest startable job, and fair-share standing, and how to find out why a job is pending.

## Code in this folder

The two chapters have 57 listings, saved as 53 files under [`code/slurm/`](code/slurm/) and [`code/kubernetes/`](code/kubernetes/). The tables below list them in the order they appear. Each file starts with a comment that names its chapter and section. The chapters were written against Slurm 26.11 and Kubernetes 1.37, and their listings need Slurm 25.11 or later and Kubernetes 1.34 or later, with the NVIDIA GPU Operator or the AMD GPU Operator.

Things to know before you use them:

- Everything targets the chapters' example cluster (node names such as `hgx-001`, `nvl-001`, `h100-001`, `mi300x-001`, and pools `hgx`, `nvl`, `infer-h100`, `infer-mi300x`). Adapt names, counts, and memory sizes to your own hardware.
- Placeholders such as `<yy.mm>`, `<name>`, and `<other flags from Chapter 8>` are kept exactly as the chapters print them. Fill them in yourself.
- The install commands pin the versions that the chapters were written against. Check each project's releases for the current version before you install.
- Files that end in `.console.txt` are console transcripts. Lines that start with `$` are commands; other lines are continuation lines or the sample output printed in the chapter. They are not scripts.
- `slurm.conf` appears in five parts: parts 1 to 3 in Chapter 11A and parts 4 and 5 in Chapter 11B. Each part is a fragment of one file, and later parts say which earlier lines they replace or extend.
- Files marked as fragments in the tables cannot run or be applied on their own.
- `queue_wait.py` is printed in five parts in Chapter 11B and saved here as one file.

### Chapter 11A: Cluster Orchestration with Slurm and Kubernetes

| File (under `code/`) | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| [`slurm/gres.conf`](code/slurm/gres.conf) | GPU autodetection for the four pools (NVML for NVIDIA nodes, RSMI for AMD nodes) | Install as `/etc/slurm/gres.conf`, then restart `slurmd` | Slurm 25.11 or later |
| [`slurm/slurmd-show-hardware.console.txt`](code/slurm/slurmd-show-hardware.console.txt) | `slurmd -C` and the node line it prints, with the detected GPU type. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, run on a compute node |
| [`slurm/slurm.conf.part1`](code/slurm/slurm.conf.part1) | Cluster, scheduler, accounting, cgroup plugins, and node definitions. Fragment: one of five parts of the same slurm.conf; not a complete file on its own. | Merge into `/etc/slurm/slurm.conf` with parts 2 to 5 | Slurm 25.11 or later, slurmdbd |
| [`slurm/cgroup.conf`](code/slurm/cgroup.conf) | cgroup limits that confine each job to its own cores, GPUs, and memory | Install as `/etc/slurm/cgroup.conf` | Slurm 25.11 or later |
| [`slurm/srun-gpu-isolation-test.console.txt`](code/slurm/srun-gpu-isolation-test.console.txt) | Two-GPU test that checks `ConstrainDevices` is working. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, NVIDIA GPUs, a `debug` partition |
| [`slurm/slurmd-show-gres.console.txt`](code/slurm/slurmd-show-gres.console.txt) | `slurmd -G` and the cores nearest each GPU, which `--gpu-bind=closest` uses. Includes the sample output printed in the chapter, which is abbreviated. | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, run on a compute node |
| [`slurm/slurm.conf.part2`](code/slurm/slurm.conf.part2) | The `hgx`, `nvl`, `infer`, and `debug` partitions. Fragment: one of five parts of the same slurm.conf. | Merge into `/etc/slurm/slurm.conf` | Slurm 25.11 or later |
| [`slurm/srun-container.console.txt`](code/slurm/srun-container.console.txt) | Running a containerized command with Pyxis and Enroot. Keeps the chapter's `<yy.mm>` placeholder and its sample output. | Console transcript: type the commands that follow each `$` prompt; replace `<yy.mm>` with an image tag | Slurm 25.11 or later, Pyxis, Enroot |
| [`slurm/slurm.conf.part3`](code/slurm/slurm.conf.part3) | Prolog, epilog, and periodic health check hooks. Fragment: one of five parts of the same slurm.conf. | Merge into `/etc/slurm/slurm.conf` | Slurm 25.11 or later, LBNL NHC |
| [`slurm/10-gpu-health.sh`](code/slurm/10-gpu-health.sh) | Prolog and epilog script that fails, so that Slurm drains the node, when a GPU is missing or reports uncorrectable ECC errors | Install as `/etc/slurm/prolog.d/10-gpu-health.sh` and link it into `epilog.d`; Slurm runs it as root | Slurm 25.11 or later, `nvidia-smi`, or `amd-smi` and `jq` |
| [`slurm/node-drain-runbook.console.txt`](code/slurm/node-drain-runbook.console.txt) | Day-to-day commands for spotting, draining, and explaining unhealthy nodes. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, administrator rights |
| [`slurm/node-resume.console.txt`](code/slurm/node-resume.console.txt) | Returning a repaired node to service | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, administrator rights |
| [`kubernetes/taint-example.console.txt`](code/kubernetes/taint-example.console.txt) | Tainting one node, to explain what a taint is. Example only: the real taints are in `taint-pools.console.txt`. | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl |
| [`kubernetes/toleration-example.yaml.fragment`](code/kubernetes/toleration-example.yaml.fragment) | The toleration that matches that taint. Fragment: lines from a pod specification. | Add under `spec` in a pod template | Kubernetes 1.34 or later, kubectl |
| [`kubernetes/gpu-operator-values.yaml`](code/kubernetes/gpu-operator-values.yaml) | Helm values for the NVIDIA GPU Operator: driver from the OS image, mixed MIG strategy, tolerations | Pass with `-f` to `helm install` (see the next row) | Kubernetes 1.34 or later, kubectl, Helm |
| [`kubernetes/helm-install-nvidia-gpu-operator.console.txt`](code/kubernetes/helm-install-nvidia-gpu-operator.console.txt) | Helm commands that install the NVIDIA GPU Operator. Pins the version used in the chapter (v26.7.3). | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, Helm |
| [`kubernetes/amd-gpu-operator-values.yaml`](code/kubernetes/amd-gpu-operator-values.yaml) | Helm values for the AMD GPU Operator, including the DeviceConfig tolerations and the config manager | Pass with `-f` to `helm install` (see the next row) | Kubernetes 1.34 or later, kubectl, Helm, cert-manager |
| [`kubernetes/helm-install-amd-gpu-operator.console.txt`](code/kubernetes/helm-install-amd-gpu-operator.console.txt) | Helm commands that install the AMD GPU Operator. Pins the version used in the chapter (v1.5.1). | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, Helm, cert-manager |
| [`kubernetes/kubectl-node-allocatable.console.txt`](code/kubernetes/kubectl-node-allocatable.console.txt) | First check on a new GPU node: its allocatable vendor resources. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, `jq` |
| [`kubernetes/helm-install-nvidia-dra-driver.console.txt`](code/kubernetes/helm-install-nvidia-dra-driver.console.txt) | Installing NVIDIA's DRA driver with GPU allocation turned off (used for ComputeDomains). Pins the version used in the chapter (25.12.0). | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, Helm |
| [`kubernetes/mig-partition-h100.console.txt`](code/kubernetes/mig-partition-h100.console.txt) | Cordon, relabel, and uncordon a node to apply the `all-1g.10gb` MIG layout. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, NVIDIA GPU Operator with MIG Manager |
| [`kubernetes/amd-dcm-configmap.yaml`](code/kubernetes/amd-dcm-configmap.yaml) | ConfigMap with two Device Config Manager profiles (`cpx-nps4`, `spx-nps1`) | `kubectl apply -f amd-dcm-configmap.yaml` | Kubernetes 1.34 or later, kubectl, AMD GPU Operator |
| [`kubernetes/amd-partition-mi300x.console.txt`](code/kubernetes/amd-partition-mi300x.console.txt) | Taint, relabel, and untaint a node to partition MI300X GPUs. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, AMD GPU Operator with DCM |
| [`kubernetes/taint-pools.console.txt`](code/kubernetes/taint-pools.console.txt) | Taints that reserve the training pools and the inference pools | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, nodes labeled with `pool` |
| [`kubernetes/install-kueue.console.txt`](code/kubernetes/install-kueue.console.txt) | Installing Kueue from its release manifests. Pins the version used in the chapter (v0.20.8). | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl |
| [`kubernetes/kueue-flavors.yaml`](code/kubernetes/kueue-flavors.yaml) | ResourceFlavors `b200` and `gb200` with node labels and tolerations | `kubectl apply -f kueue-flavors.yaml` | Kubernetes 1.34 or later, kubectl, Kueue |
| [`kubernetes/kueue-queues.yaml`](code/kubernetes/kueue-queues.yaml) | The `training` ClusterQueue with quotas for both pools, and a LocalQueue in `pretrain` | `kubectl apply -f kueue-queues.yaml` | Kubernetes 1.34 or later, kubectl, Kueue, a `pretrain` namespace |
| [`kubernetes/helm-install-volcano.console.txt`](code/kubernetes/helm-install-volcano.console.txt) | Helm commands that install Volcano. Pins the version used in the chapter (1.16.1). | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl, Helm |
| [`kubernetes/volcano-queue-serving.yaml`](code/kubernetes/volcano-queue-serving.yaml) | Initial Volcano queue for online serving | `kubectl apply -f volcano-queue-serving.yaml` | Kubernetes 1.34 or later, kubectl, Volcano |

### Chapter 11B: Job Scheduling: Placement, Fair Share, and Preemption

| File (under `code/`) | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| [`slurm/topology.yaml`](code/slurm/topology.yaml) | Tree topology for the `hgx` pool and block topology for the `nvl` pool | Install as `/etc/slurm/topology.yaml`, next to slurm.conf | Slurm 25.11 or later |
| [`slurm/slurm.conf.part4`](code/slurm/slurm.conf.part4) | IMEX switch plugin and a longer `max_switch_wait`. Fragment: one of five parts of the same slurm.conf. | Merge into `/etc/slurm/slurm.conf`; it replaces one line from part 3 and extends one from part 2 | Slurm 25.11 or later |
| [`slurm/llm-pretrain-hgx.sbatch`](code/slurm/llm-pretrain-hgx.sbatch) | Job script for the 64-GPU job on eight `hgx` servers under one SU switch. Not runnable as is: keeps the chapter's `<yy.mm>` and `<other flags from Chapter 8>` placeholders. | `sbatch llm-pretrain-hgx.sbatch` after filling in the placeholders | Slurm 25.11 or later, Pyxis, the Chapter 8 training script |
| [`slurm/llm-pretrain-nvl.sbatch.fragment`](code/slurm/llm-pretrain-nvl.sbatch.fragment) | The `#SBATCH` lines that change for the `nvl` pool (16 trays of four GPUs, placed in one rack by the block topology). Fragment: only the directives that differ from the hgx job script; cannot run alone. | Swap these lines into the `hgx` job script | Slurm 25.11 or later |
| [`kubernetes/label-scalable-units.console.txt`](code/kubernetes/label-scalable-units.console.txt) | Labeling nodes with their scalable unit for Kueue TAS | Console transcript: type the commands that follow each `$` prompt | Kubernetes 1.34 or later, kubectl |
| [`kubernetes/kueue-topologies.yaml`](code/kubernetes/kueue-topologies.yaml) | Kueue Topology objects for the `hgx` fabric and the NVL72 racks | `kubectl apply -f kueue-topologies.yaml` | Kubernetes 1.34 or later, kubectl, Kueue with topology-aware scheduling |
| [`kubernetes/jobset-llm-hgx.yaml`](code/kubernetes/jobset-llm-hgx.yaml) | JobSet for the 64-GPU job with a required-topology annotation. Keeps the chapter's `<yy.mm>` placeholder. The chapter omits the RDMA devices and shared-memory volume a production job needs. | `kubectl apply -f jobset-llm-hgx.yaml` after replacing `<yy.mm>` | Kubernetes 1.34 or later, kubectl, Kueue, JobSet controller |
| [`kubernetes/computedomain-and-nvl-podtemplate.yaml`](code/kubernetes/computedomain-and-nvl-podtemplate.yaml) | ComputeDomain for an NVL72 rack, plus the pod-template changes for the `nvl` pool. Fragment: the second YAML document lists only the fields to change in the JobSet pod template; the file cannot be applied as a whole. | Apply the first document; merge the second into the JobSet's pod template | Kubernetes 1.34 or later, kubectl, NVIDIA DRA driver, Kueue |
| [`kubernetes/dynamographdeployment-deepseek-v3.yaml`](code/kubernetes/dynamographdeployment-deepseek-v3.yaml) | Scheduling-related part of a Dynamo deployment whose worker spans two servers. Fragment: the frontend component is omitted in the chapter. | Complete it with a frontend component, then `kubectl apply -f` | Kubernetes 1.34 or later, kubectl, Dynamo operator, LWS 0.7.0 or later, Volcano |
| [`slurm/sacctmgr-accounts.console.txt`](code/slurm/sacctmgr-accounts.console.txt) | Accounts with fair-share values for each kind of work, and a user in two accounts | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, slurmdbd |
| [`slurm/slurm.conf.part5`](code/slurm/slurm.conf.part5) | Multifactor priority, enforcement, QOS preemption, and billing weights. Fragment: one of five parts of the same slurm.conf. | Merge into `/etc/slurm/slurm.conf`; the trailing comments say what to append to the part 2 partition lines | Slurm 25.11 or later, slurmdbd |
| [`slurm/sacctmgr-qos.console.txt`](code/slurm/sacctmgr-qos.console.txt) | The `quick`, `normal`, and `scavenger` QOS tiers and which accounts may use them | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, slurmdbd |
| [`slurm/batch_infer.py`](code/slurm/batch_infer.py) | Shard-based batch inference worker that resumes after preemption: each shard's output is renamed into place only when it is complete. Not runnable as is: `generate` stands in for the model call and is not defined in the listing. | Submit with the options named in its first comment, after supplying `generate` | Slurm 25.11 or later, Python 3 |
| [`kubernetes/kueue-config-admission-fair-sharing.yaml.fragment`](code/kubernetes/kueue-config-admission-fair-sharing.yaml.fragment) | Kueue configuration keys that turn on admission fair sharing and LocalQueue metrics. Fragment: keys to add to an existing Kueue Configuration. | Add to the Configuration in ConfigMap `kueue-system/kueue-manager-config`, then restart the controller | Kubernetes 1.34 or later, kubectl, Kueue |
| [`kubernetes/kueue-cohort-and-scavenger.yaml`](code/kubernetes/kueue-cohort-and-scavenger.yaml) | Cohort, fair-sharing, and reclaim fields for `training`, plus a zero-quota `scavenger` ClusterQueue. Fragment: the first YAML document is a set of fields to add to an existing object's spec. | Add the first document's fields to the `training` ClusterQueue; apply the second document | Kubernetes 1.34 or later, kubectl, Kueue |
| [`kubernetes/create-localqueues.sh`](code/kubernetes/create-localqueues.sh) | Shell loop that creates a weighted LocalQueue in each namespace | `bash create-localqueues.sh` | Kubernetes 1.34 or later, kubectl, Kueue, the four namespaces |
| [`kubernetes/volcano-scheduler-actions.conf.fragment`](code/kubernetes/volcano-scheduler-actions.conf.fragment) | Volcano scheduler actions extended with `reclaim`. Fragment: one line of an existing scheduler configuration. | Edit key `volcano-scheduler.conf` in ConfigMap `volcano-system/volcano-scheduler-configmap` | Kubernetes 1.34 or later, kubectl, Volcano |
| [`kubernetes/volcano-queues.yaml`](code/kubernetes/volcano-queues.yaml) | Weighted `serving` and `batch-infer` Volcano queues | `kubectl apply -f volcano-queues.yaml` | Kubernetes 1.34 or later, kubectl, Volcano |
| [`slurm/queue_wait.py`](code/slurm/queue_wait.py) | Queue wait (p50 and p90) of the jobs that started in the last seven days, and the pending jobs with the age of the oldest, by account and job-size band. The chapter prints it in five parts; this is the complete file. | `./queue_wait.py` on a Slurm login node; it runs `sacct` and `squeue` itself | Slurm 25.11 or later, slurmdbd, Python 3 |
| [`slurm/largest_free.sh`](code/slurm/largest_free.sh) | Idle nodes and GPUs in each SU and rack | `./largest_free.sh` | Slurm 25.11 or later, the example cluster's node names |
| [`slurm/largest_free.console.txt`](code/slurm/largest_free.console.txt) | Example run of `largest_free.sh`. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later |
| [`kubernetes/kueue-wait-p95.promql`](code/kubernetes/kueue-wait-p95.promql) | 95th-percentile admission wait per namespace over the last day | Paste into a Prometheus query | Prometheus scraping Kueue with LocalQueue metrics enabled |
| [`slurm/pending-job-investigation.console.txt`](code/slurm/pending-job-investigation.console.txt) | Four commands for finding out why a Slurm job is pending. Includes the sample output printed in the chapter. | Console transcript: type the commands that follow each `$` prompt | Slurm 25.11 or later, slurmdbd |
| [`kubernetes/pending-workload-investigation.console.txt`](code/kubernetes/pending-workload-investigation.console.txt) | Three commands for finding out why a Kueue workload is pending. Keeps the chapter's `<name>` placeholder. | Console transcript: type the commands that follow each `$` prompt; replace `<name>` | Kubernetes 1.34 or later, kubectl, Kueue |

## Study worksheet

See [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab, and answers. It covers both parts.
