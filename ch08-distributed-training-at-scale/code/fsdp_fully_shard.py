# Chapter 8, "Distributed Training at Scale"
# Section: Distributed Training Frameworks > Three starting points (PyTorch FSDP)
#
# Wrap each layer, then the root model, with fully_shard so that the same
# training loop runs sharded. Reproduced exactly as printed in the chapter.
#
# This is a fragment and cannot run alone: `model` (a module with a `.layers`
# attribute) is not defined here. The API is version-sensitive, so check the
# current PyTorch distributed documentation before adapting it.

from torch.distributed.fsdp import fully_shard

for layer in model.layers:
    fully_shard(layer)
fully_shard(model)
