# Chapter 7, "Storage and Data Pipeline Architecture"
# Section: Checkpoints: The burst that stops the job
#          (Three ways to write the same checkpoint)
# Collects the model and optimizer state and starts an asynchronous save with
# PyTorch Distributed Checkpoint.
# Fragment: it cannot run alone. It assumes `model`, `optimizer`, and `step`
# exist inside a distributed training loop, and that /lustre/ckpt is writable.

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict

model_sd, optim_sd = get_state_dict(model, optimizer)
state = {"model": model_sd, "optim": optim_sd, "step": step}

# Returns right after the in-memory snapshot; the write runs in the background
future = dcp.async_save(state, checkpoint_id=f"/lustre/ckpt/step_{step}")

# ... training continues ...

future.result()   # wait for the last save before starting the next one
