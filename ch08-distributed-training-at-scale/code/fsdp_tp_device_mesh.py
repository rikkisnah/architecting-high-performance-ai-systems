# Chapter 8, "Distributed Training at Scale"
# Section: Distributed Training Frameworks > Three starting points (PyTorch FSDP)
#
# Composing FSDP with tensor parallelism through a device mesh: tensor
# parallelism on the intra-node axis ("tp"), FSDP sharding on the inter-node
# axis ("dp"). Reproduced exactly as printed in the chapter.
#
# This is a fragment and cannot run alone: the chapter does not show the
# imports, and `model` and `tp_plan` are not defined here. The API is
# version-sensitive, so check the current PyTorch distributed documentation
# before adapting it.

mesh = init_device_mesh("cuda", (8, 8), mesh_dim_names=("dp", "tp"))
model = parallelize_module(model, mesh["tp"], tp_plan)
model = fully_shard(model, mesh=mesh["dp"])
