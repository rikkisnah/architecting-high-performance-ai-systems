# Chapter 8: Distributed Training at Scale

## Summary

One GPU can only train a model that fits in its memory, one batch at a time. This chapter organizes distributed training around what you choose to split when that is not enough. Splitting the input gives data parallelism (shard the batch) and context parallelism (shard the sequence). Splitting the stored state gives the ZeRO family, which shards optimizer states, gradients and parameters while leaving the computation unchanged. Splitting the computation gives tensor, pipeline and expert parallelism, the only tier that can handle a layer too large for one device.

Every split is paid for in communication, so the chapter then opens up the collectives underneath (all-reduce, reduce-scatter, all-gather, all-to-all), the ring and tree algorithms, a two-term cost model, and the choices a collective communication library makes. With costs in view it shows how to compose strategies so each one's traffic lands on a link that can carry it, and where strong and weak scaling stop paying off. It finishes with Megatron-LM, DeepSpeed and PyTorch FSDP, showing the configuration idiom of each and how the three have converged.

## What you will learn

- The three things you can split (input, state, computation) and the order in which to reach for them.
- How data parallelism and context parallelism work and why they share the same parameter-communication machinery.
- How the three ZeRO stages reduce per-GPU memory and what each costs in communication volume.
- How tensor, pipeline and expert parallelism divide a model, and the communication pattern each one creates.
- What the main collectives do, how a ring all-reduce works, and when a ring or a tree is the better algorithm.
- How to place each strategy on the right tier of the network, and how to reason about strong and weak scaling.
- How Megatron-LM, DeepSpeed and PyTorch FSDP express the same ideas as launch flags, a JSON file and native Python.

## Code in this folder

The chapter has four listings, all in its final section on frameworks. They are reproduced exactly as printed. The chapter itself cautions that flag names, JSON keys and API calls are version-sensitive and are shown to convey the shape of each framework's configuration, so check each framework's current documentation before adapting them.

| File | What it shows | How to run it | Requirements |
| --- | --- | --- | --- |
| [code/megatron_launch.sh](code/megatron_launch.sh) | Megatron-LM launch command declaring tensor-parallel size 8, pipeline-parallel size 4 and context-parallel size 2, with sequence parallelism and overlap flags | Fragment: shows the parallelism flags only. Use it as a reference when writing your own launch command from a Megatron-LM checkout. | Megatron-LM (provides `pretrain_gpt.py`), PyTorch (`torchrun`), a multi-GPU cluster. Not included here. |
| [code/ds_config_zero3.json](code/ds_config_zero3.json) | DeepSpeed configuration selecting ZeRO stage 3 (full parameter sharding) with communication overlap and prefetch | Not run on its own: it is a configuration file that a DeepSpeed training script loads. | DeepSpeed and a training script that uses it. Not included here. |
| [code/fsdp_fully_shard.py](code/fsdp_fully_shard.py) | PyTorch FSDP: wrap each layer and then the root model with `fully_shard` | Fragment: cannot run alone because `model` is not defined. Paste into a training script after the model is built. | PyTorch with `torch.distributed.fsdp.fully_shard`, and your own model. |
| [code/fsdp_tp_device_mesh.py](code/fsdp_tp_device_mesh.py) | Composing FSDP with tensor parallelism through a device mesh with a `dp` axis and a `tp` axis | Fragment: cannot run alone. The chapter does not show the imports, and `model` and `tp_plan` are not defined. | PyTorch distributed APIs, your own model and a tensor-parallel plan. |

Note on `ds_config_zero3.json`: JSON has no comment syntax, so this file carries no header comment. It comes from Chapter 8, section "Distributed Training Frameworks", subsection "Three starting points" (DeepSpeed).

## Study worksheet

See [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab based on these listings, and answers.
