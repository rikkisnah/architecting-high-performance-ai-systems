# Chapter 7: Storage and Data Pipeline Architecture

## Summary

A GPU that waits for data, or that stops while a checkpoint is written, costs as much as a GPU that computes. This chapter calls that lost time the storage tax and shows how to measure and shrink it. It follows one illustrative job: a 13-billion-parameter image-and-text model trained on 64 servers with 512 GPUs, where a step takes 3.2 seconds when the compute needs only 2.0, and where the whole job freezes for two minutes every half hour.

The chapter walks through the five tiers where data lives, shows how to size storage from the job's own read rate and checkpoint burst, and explains why 400 million small files overload a parallel file system while a few thousand shards do not. It then covers local NVMe, NVMe over Fabrics, and GPUDirect Storage with their limits, the PyTorch data loader settings that keep GPUs fed, sharded and asynchronous checkpoints, and how to pick a checkpoint interval. It ends with the KV cache that a serving workload needs, and with the full before-and-after bill: the tax falls from 42.7% to 5.4%. All numbers are illustrative assumptions that you can replace with your own.

## What you will learn

- Name the five places data lives in an AI cluster and what each one trades away
- Size storage from samples per second, bytes per sample, and GPU count, and size the checkpoint burst separately
- Explain the small-file problem on a parallel file system and why sharding fixes it
- Decide where local NVMe, NVMe-oF, and GPUDirect Storage help, and where they do not
- Measure the data wait fraction and trace a high value to the stage that causes it
- Compare three ways of writing a checkpoint and choose an interval with Young's formula and the loss curve
- Estimate KV cache size for a serving model and check whether loading a saved cache beats rebuilding it

## Code in this folder

All files are in [`code/`](code/). The shell and PyTorch listings are kept exactly as the chapter prints them, with a header comment added that names the section they come from.

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `code/storage_math.py` | The arithmetic behind every number in the chapter: read demand, checkpoint size and stalls, best checkpoint interval, storage tax, KV cache size, load versus rebuild | `python3 storage_math.py` | Python 3 standard library only |
| `code/test_storage_math.py` | Unit tests that pin the model to the numbers printed in the chapter | `python3 -m unittest -v test_storage_math` (from inside `code/`) | Python 3 standard library only |
| `code/lustre_stripe_layout.sh` | Setting and checking a Lustre stripe layout for a directory of shards | Run the commands one at a time on a Lustre client, with your own path | `lfs` from the Lustre client, a mounted Lustre file system |
| `code/nvme_of_connect.sh` | Discovering and connecting to an NVMe-oF target over RDMA | Run the commands one at a time, with your own address and qualified name | `nvme` from `nvme-cli`, root rights, an RDMA-capable network path to a storage target |
| `code/dataloader_settings.py` | The four `DataLoader` settings that let loading overlap with compute | Fragment, cannot run alone: paste into a training script that defines `dataset` and imports `DataLoader` | Python 3.10 or newer, PyTorch 2.x |
| `code/data_wait_fraction.py` | A function that measures the share of wall time a loop spends waiting for the next batch | Defines a function only: `from data_wait_fraction import data_wait_fraction`, then call it with your loader and step function | Python 3 standard library; PyTorch only if you pass it a `DataLoader` |
| `code/async_checkpoint_save.py` | Starting an asynchronous, sharded save with PyTorch Distributed Checkpoint | Fragment, cannot run alone: paste into a training loop that defines `model`, `optimizer`, and `step` | PyTorch 2.x, a writable checkpoint path |
| `code/fio_storage_tests.sh` | Two `fio` tests: a checkpoint-shaped write and a small-file random read | Run each command on a GPU node, with your own directories | `fio`, write access to the test directories |

Notes on the model script:

- `storage_math.py` is the script the chapter calls `chapter7_storage_math.py`. It was renamed for this folder, and the test's import path was changed so that both files run from `code/` with no other setup.
- The chapter also names a few commands inline without a listing: `gdscheck -p` and `gds_stats -p <pid> -l 3` for GPUDirect Storage, and `iostat -x 1` for storage reads. They are not saved as files.

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for key terms, questions, worked exercises, a hands-on lab, and answers.
