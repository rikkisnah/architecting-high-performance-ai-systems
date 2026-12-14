# Chapter 8, "Distributed Training at Scale"
# Section: Distributed Training Frameworks > Three starting points (Megatron-LM)
#
# Launch command for a Megatron-LM job with tensor-parallel size 8,
# pipeline-parallel size 4 and context-parallel size 2, reproduced exactly as
# printed in the chapter.
#
# This is a fragment: it shows only the parallelism flags. pretrain_gpt.py is
# Megatron-LM's script and is not included in this repository. Flag names are
# version-sensitive, so check the current Megatron-Core parallelism guide
# before adapting it.

torchrun --nproc_per_node=8 pretrain_gpt.py \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 4 \
    --context-parallel-size 2 \
    --sequence-parallel \
    --num-layers 80 --hidden-size 8192 \
    --micro-batch-size 1 --global-batch-size 512 \
    --overlap-grad-reduce --overlap-param-gather \
    --bf16
