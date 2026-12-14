# Chapter 11, "Cluster Orchestration and Job Scheduling"
# Section: "Sharing the cluster: quotas, fair share, and preemption" > "The same policy in Kueue and Volcano"

while IFS=: read -r ns cq weight; do
  kubectl apply -f - <<YAML
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: train
  namespace: $ns
spec:
  clusterQueue: $cq
  fairSharing:
    weight: "$weight"
YAML
done <<'QUEUES'
pretrain:training:50
posttrain:training:30
experiments:training:20
batch-infer:scavenger:1
QUEUES
