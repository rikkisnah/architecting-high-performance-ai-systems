# Chapter 7, "Storage and Data Pipeline Architecture"
# Section: Keeping the GPUs fed: The data loader
# The four DataLoader settings that decide whether loading overlaps with compute.
# Fragment: it cannot run alone. It assumes DataLoader is imported from
# torch.utils.data and that a `dataset` object already exists.

loader = DataLoader(
    dataset,
    batch_size=64,
    num_workers=8,            # parallel loader processes per GPU process
    pin_memory=True,          # page-locked buffers for faster host-to-GPU copy
    prefetch_factor=4,        # batches prepared ahead, per worker
    persistent_workers=True,  # do not restart workers every epoch
)
