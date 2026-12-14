# Chapter 7, "Storage and Data Pipeline Architecture"
# Section: Keeping the GPUs fed: The data loader
#          (Measuring the data wait before changing anything)
# Measures the share of wall-clock time a training loop spends waiting for the
# next batch. This file only defines the function: import it and pass your own
# loader and train_step. On a GPU, call torch.cuda.synchronize() at the end of
# train_step, so the clock includes the GPU's work.

import time

def data_wait_fraction(loader, train_step, steps=100):
    """Share of wall time the loop spends waiting for the next batch."""
    wait, start = 0.0, time.perf_counter()
    batches = iter(loader)
    for _ in range(steps):
        t0 = time.perf_counter()
        batch = next(batches)                  # blocks if the loader is behind
        wait += time.perf_counter() - t0
        train_step(batch)
    return wait / (time.perf_counter() - start)
