# Chapter 7 worksheet: Storage and Data Pipeline Architecture

Use this worksheet after reading the chapter. The numbers refer to the chapter's illustrative job: a 13-billion-parameter model trained on 64 servers with 512 GPUs. Answers are at the end, hidden until you open them.

## Learning objectives

After completing this worksheet you should be able to:

- Place a piece of data (raw dataset, live checkpoint, hot shard, batch) in the right storage tier and say who can see it there
- Work out a job's steady read demand and its checkpoint burst from first principles
- Explain why metadata operations, not bandwidth, can be what the GPUs wait on
- Measure a data wait fraction and map it to a likely cause
- Compute checkpoint stall, the best checkpoint interval, and the share of wall time lost
- Estimate KV cache size and decide which tier, if any, is worth saving it to
- Combine loader wait and checkpoint loss into one storage tax

## Key terms

| Term | Definition |
|---|---|
| Storage tax | The share of wall time the GPUs are not computing because of storage |
| Object storage | The large, durable, low-cost tier for raw datasets and finished checkpoints, reached through an object API with slow individual requests |
| Shared file system | The tier that gives every node the same view of the same files; the main road for training data and live checkpoints |
| Parallel file system | A file system that spreads one namespace over many storage servers so that bandwidth grows as servers are added |
| Metadata server | In Lustre, the server that keeps file names, permissions, and the location of each file's data |
| Object storage target (OST) | The unit in which Lustre's object storage servers hold file data |
| Stripe | A piece of a large file, placed round-robin across several OSTs so that one read pulls from many servers |
| Small-file problem | A dataset whose bytes are modest but whose file-open count overwhelms the metadata path |
| Shard | A large file, typically a few hundred megabytes, that packs thousands of samples and is read from start to end |
| Local NVMe | The flash inside each server: fast and close, but visible to that server only |
| NVMe-oF | NVMe over Fabrics: using another machine's NVMe drives over a network with the same NVMe commands, over RDMA or TCP |
| RDMA | Remote direct memory access: one machine reads and writes another's memory without going through the operating system on every transfer |
| GPUDirect Storage (GDS) | A path that lets a drive or a supported network file system deliver data straight to GPU memory, skipping the copy through CPU memory |
| Compatibility mode | The GDS setting under which the library quietly falls back to an ordinary read and copy when the direct path is not available |
| Data loader | The stage between file system and GPU that reads, decodes, augments, batches, and copies samples |
| Data wait fraction | The share of wall-clock time the training loop spends waiting for the next batch |
| Checkpoint | A saved copy of the training state, so that a failed job restarts from it and not from step zero |
| Young's formula | The first-order best checkpoint interval: the square root of 2 x checkpoint cost x mean time between failures |
| KV cache | The keys and values of all earlier tokens that each layer keeps during generation, so they are not recomputed |
| Prefix caching | Keeping the cache blocks of finished requests so that a new request with the same opening text skips that part of the prefill |

## Check your understanding

1. List the five places data lives, from farthest to nearest the GPU, and name one thing that lives in each.
2. Which three quantities do you multiply to get a job's steady read demand?
3. Why can a text pretraining job sit on a modest file system while a video job cannot?
4. The story job needs only about 0.8 GB/s of reads, yet its GPUs wait on storage. What are they waiting on, and why?
5. What does packing the dataset into shards change, and what does it leave unchanged?
6. Shard size is described as a trade. What goes wrong when shards are too small, and what when they are too large?
7. Give two reasons a checkpoint that exists only on a node's local NVMe is not yet safe or complete.
8. GPUDirect Storage has a compatibility mode. Why can that mode hide a problem, and how do you find out which path you actually got?
9. Why does GPUDirect Storage do little for the chapter's image pipeline?
10. Your data wait is high, the CPU is idle, and I/O wait is high. Which stage is the likely cause, and what is the first check? What would point to decoding instead?
11. With an asynchronous save, the write to storage takes as long as before. Why does the stall still fall to about a second? What rule must you follow before starting the next save?
12. A KV cache and a checkpoint ask nearly opposite things of storage. Name two differences.

## Worked exercises

### Exercise 1: Read demand and file opens

The story job has 512 GPUs. Each GPU consumes 8 samples per second, a sample is about 200 KB, and each sample is stored as about 5 small files.

a. Compute the steady read demand of the whole job in GB/s.
b. Compute the file opens per second.
c. A video-clip job of the same size consumes 10 clips per second per GPU at 3 MB per clip. Compute its read demand and compare it with the answer to part a.

### Exercise 2: Checkpoint size and write sizing

The model has 13 billion parameters. The saved state per parameter is 2 bytes of bf16 weights, 4 bytes of fp32 master weights, and 4 bytes for each of Adam's two moment estimates.

a. Compute the checkpoint size in GB.
b. Compute the write bandwidth needed to land it in a 10-second window, and in a 60-second window.
c. A managed Lustre service quotes read throughput per provisioned terabyte, and its aggregate write is up to half of its read rating. At the 500 MB/s per TB tier, how many TB must you provision for the 10-second window?
d. Compute each node's share of the checkpoint across 64 nodes.

### Exercise 3: Stall, interval, and time lost

Use the 182 GB checkpoint and a job that fails on average every 16 hours.

a. Compute the stall for one writer at 1.5 GB/s, and for 64 nodes writing shards at 30 GB/s in total.
b. The share of wall time lost is roughly C / interval + interval / (2 x M). Compute it for the starting point: one writer, a checkpoint every 30 minutes.
c. Use Young's formula to find the best interval for a 1-second stall, and the loss at that interval.
d. The team chose a 10-minute interval with the 1-second stall. Compute the loss and compare it with part c.

### Exercise 4: The storage tax

The share of GPU time doing real work is (compute time / step time) x (1 - checkpoint loss). Compute time is 2.0 seconds per step.

a. Compute the data wait fraction at a 3.2-second step and at a 2.1-second step.
b. Compute the real-work share before the fixes (3.2-second step, loss from Exercise 3b) and after (2.1-second step, loss from Exercise 3d). State the storage tax in each case.
c. Compute the GPU-hours handed back on 512 GPUs over a 30-day run.

### Exercise 5: KV cache size, and load or rebuild

Each token adds 2 x layers x key-value heads x head size x bytes per value. The model has 40 layers and a head size of 128 values at 2 bytes each. Weights take 26 GB of an 80 GB GPU.

a. Compute the cache per token with 40 key-value heads and with 8 grouped heads.
b. For a conversation of 8,192 tokens, compute the cache size in both cases and the upper bound on how many conversations fit beside the weights.
c. Rebuilding costs about 2 x parameters floating-point operations per token. At 200 TFLOPS sustained, compute the rebuild time per token and for a 4,000-token shared prefix.
d. The model script assumes 50 GB/s for host memory, 7 GB/s for one local NVMe drive, and 3 GB/s for a shared file system client. With 40 heads cached, compute the read-back time of the 4,000-token prefix from each tier, and say which tiers beat rebuilding.

## Hands-on lab

The lab uses the files in [`code/`](code/) and needs only Python 3.

### Part A: Reproduce the chapter's numbers

1. From inside `code/`, run `python3 storage_math.py`.
2. Find these chapter figures in the output: the 182 GB checkpoint, the 0.82 GB/s read demand, the three stalls with their best intervals, the data wait before and after, the useful share before and after, and the KV cache load times per tier.
3. Run `python3 -m unittest -v test_storage_math` and confirm that all tests pass.

### Part B: Change one assumption

The chapter quotes a mean time to failure of 7.9 hours for 1,024-GPU jobs in one study. See what that failure rate would do to this job.

1. Before you edit anything, predict: will the best checkpoint interval get longer or shorter? Will the loss at the best interval rise or fall?
2. In a copy of `storage_math.py`, change `JOB_MTBF_HOURS = 16.0` to `JOB_MTBF_HOURS = 7.9` and run it again.
3. Record the new best interval and loss for each of the three write methods, and the new baseline loss at 30 minutes.
4. Run the tests against your edited copy. Note which tests fail and explain why that is the expected result, not a bug.
5. Restore the original value.

### Part C: Measure a data wait

`data_wait_fraction.py` works with any iterable, so you can try it without PyTorch. From inside `code/`, save this as a scratch file and run it:

```python
import time
from data_wait_fraction import data_wait_fraction

def slow_loader():
    while True:
        time.sleep(0.01)   # pretend each batch takes 10 ms to load
        yield 1

def train_step(batch):
    time.sleep(0.01)       # pretend each step takes 10 ms to compute

print(round(data_wait_fraction(slow_loader(), train_step, steps=20), 2))
```

1. Predict the result before you run it.
2. Change the loader's sleep to 0.03 and predict again.
3. If you have PyTorch, repeat the measurement with a real `DataLoader` at `num_workers=0` and at a higher worker count, using the settings in `dataloader_settings.py`.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Object storage (raw datasets, finished checkpoints), shared file system (training data, live checkpoints), local NVMe (hot shards, checkpoint landing zone), host memory (page cache, loader queues, pinned buffers), GPU memory (the batch being computed on).
2. Samples each GPU consumes per second, bytes per sample, and the number of GPUs.
3. Tokenized text is stored as 4-byte token IDs, so a 512-GPU text job reads about 0.01 GB/s. Video clips are megabytes each, and the same-size video job reads 15.4 GB/s, over a thousand times more.
4. The metadata path. The dataset is 400 million small files, each sample needs about five opens, and at 4,096 samples per second that is about 20,000 opens per second landing on the metadata servers from thousands of loader processes reading at random.
5. It cuts the number of metadata operations (from about 20,000 opens a second to a few) and turns reads into long sequential ones. The amount of data does not shrink.
6. Too small brings the small-file problem back. Too large makes it hard to shuffle well and to spread work evenly across many workers. A few hundred megabytes is a common starting point, to be confirmed by measurement.
7. Only that node can see its local drives, and the data may be lost with the node if it fails. A checkpoint counts as complete only when its last file is on durable storage (shared or object), with a small marker file written last.
8. When the direct path is unavailable, the library falls back to an ordinary read and copy and the application still works, so nothing visibly fails. The fallback follows the configuration setting, not the hardware. Check with `gdscheck -p` before a run, `gds_stats -p <pid> -l 3` during a run (if statistics are enabled), and look for `cufile IO mode: POSIX` in `cufile.log` with logging at `TRACE`.
9. The CPU must decode and augment the images before the GPU sees them, so the data passes through CPU memory anyway. GDS pays off for large reads that reach the GPU unchanged, such as loading model weights, or for a data stage that already runs on the GPU.
10. Storage reads; start with `iostat -x 1` and compare the per-node read rate with the sizing table. If the CPU cores were busy instead, decode or augment would be the likely stage, and the first checks would be per-core load and trying more workers or DALI.
11. The stall is only the copy of each rank's state from GPU memory into host memory; the write then runs in a background thread while training continues. Never start a second async save before the first has finished, because the buffers are still in use.
12. Any two of: a KV cache needs no durability because the model can rebuild it, while a checkpoint must reach durable storage with a marker file; a KV cache is many block-sized reads with a latency target (time to first token), while a checkpoint is a large write burst; a KV cache needs an eviction rule and a key built from a hash of the exact preceding tokens plus model version and data type. A cache tier should be fast, inexpensive, and allowed to forget.

### Worked exercises

**Exercise 1**

a. 512 x 8 x 200 KB = 819,200 KB/s, about 0.82 GB/s.
b. 512 x 8 x 5 = 20,480 opens per second (about 20,000).
c. 512 x 10 x 3 MB = 15,360 MB/s, about 15.4 GB/s. That is close to 19 times the image-text job.

**Exercise 2**

a. 2 + 4 + 4 + 4 = 14 bytes per parameter. 13 billion x 14 bytes = 182 GB.
b. 182 / 10 = 18.2 GB/s. 182 / 60 = about 3.0 GB/s.
c. Write is half of read, so 18.2 GB/s of write needs a read rating of 36.4 GB/s. 36,400 MB/s / 500 MB/s per TB = 72.8 TB, about 73 TB. The capacity is bought for bandwidth, not for space.
d. 182 / 64 = about 2.8 GB per node.

**Exercise 3**

a. One writer: 182 / 1.5 = 121.3 seconds. Sharded: 182 / 30 = 6.1 seconds.
b. M = 16 x 3,600 = 57,600 s. Interval = 1,800 s. Loss = 121.3 / 1,800 + 1,800 / (2 x 57,600) = 0.0674 + 0.0156 = 0.083, or 8.3%.
c. Best interval = sqrt(2 x 1 x 57,600) = 339 s, about 5.7 minutes. Loss there = 1 / 339 + 339 / 115,200 = 0.0059, about 0.59%.
d. Loss = 1 / 600 + 600 / 115,200 = 0.0017 + 0.0052 = 0.0069, about 0.7%. That is only about 0.1 percentage points above the minimum, which shows how flat the bottom of the curve is.

**Exercise 4**

a. 1 - 2.0 / 3.2 = 37.5%. 1 - 2.0 / 2.1 = 4.8%.
b. Before: (2.0 / 3.2) x (1 - 0.083) = 0.625 x 0.917 = 57.3% real work, so the tax is 42.7%. After: (2.0 / 2.1) x (1 - 0.0069) = 0.952 x 0.993 = 94.6% real work, so the tax is 5.4%.
c. 512 x 30 x 24 = 368,640 GPU-hours in the run. 368,640 x (0.9458 - 0.5731) = about 137,400 GPU-hours. The chapter rounds this to about 137,000.

**Exercise 5**

a. 40 heads: 2 x 40 x 40 x 128 x 2 = 819,200 bytes, about 819 KB. 8 heads: 2 x 40 x 8 x 128 x 2 = 163,840 bytes, about 164 KB.
b. 40 heads: 8,192 x 819,200 bytes = 6.7 GB. Free memory is 80 - 26 = 54 GB, and 54 / 6.7 = 8.05, so at most 8. 8 heads: 1.34 GB, and 54 / 1.34 = 40.2, so at most 40. Both are upper bounds because the serving software needs memory too.
c. 2 x 13e9 / 200e12 = 0.00013 s = 0.13 ms per token. 4,000 tokens x 0.13 ms = 0.52 s.
d. The prefix is 4,000 x 819,200 bytes = 3.28 GB. Host memory: 3.28 / 50 = 0.07 s. Local NVMe: 3.28 / 7 = 0.47 s. Shared file system: 3.28 / 3 = 1.09 s. Rebuilding takes 0.52 s, so host memory wins clearly (about 8 times faster), NVMe is a small gain, and the shared file system loses.

### Hands-on lab

**Part A.** The output lists a 182 GB checkpoint, a 0.82 GB/s steady read, 20,480 file opens per second, and these three lines for the write methods:

```text
rank 0 writes alone                  stall  121.3 s  optimum every  62.3 min  overhead there 6.49%
every node writes a shard            stall    6.1 s  optimum every  13.9 min  overhead there 1.45%
snapshot, then write in background   stall    1.0 s  optimum every   5.7 min  overhead there 0.59%
```

It also reports a data wait of 37.5% before and 4.8% after, a useful share of 57.3% before and 94.6% after, and 137403 GPU-hours recovered per 30 days. The test run reports 11 tests, all passing.

**Part B.** A shorter time between failures means more rework per interval, so the best interval gets shorter and the loss at the best interval rises. With `JOB_MTBF_HOURS = 7.9` the script prints:

```text
rank 0 writes alone                  stall  121.3 s  optimum every  43.8 min  overhead there 9.24%
every node writes a shard            stall    6.1 s  optimum every   9.8 min  overhead there 2.07%
snapshot, then write in background   stall    1.0 s  optimum every   4.0 min  overhead there 0.84%
```

The baseline loss at 30 minutes with one writer rises from 8.3% to 9.9%. Two of the 11 tests fail: `test_young_interval_and_overhead` and `test_storage_tax_before_and_after`. That is expected, because the tests pin the model to the numbers printed in the chapter, and those numbers assume a 16-hour failure interval.

**Part C.** The loader and the step each take about 10 ms and they run one after the other, so about half the wall time is waiting. A run of the snippet printed `0.5`; your value will vary slightly with timer resolution. With a 30 ms loader the wait is about 30 / (30 + 10), so expect a value near 0.75. For the PyTorch variant there is no fixed answer: the chapter reports 58% with `num_workers=0` and 6% with eight workers in a quick workstation test on a deliberately slow dataset, and your result depends on your CPU, your data, and your decode cost.

</details>
