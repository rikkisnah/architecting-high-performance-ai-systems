#!/usr/bin/env python3
"""The storage arithmetic behind Chapter 7, kept in one place.

Every number the chapter prints for the illustrative 64-server job comes from
these functions, and the figure script draws from them too, so the text, the
tables, and the pictures cannot drift apart. All inputs are assumptions of the
story, not measurements.

    python3 storage_math.py        # print every derived number
"""
import math

# The illustrative job: 64 servers, 8 GPUs each, a 13B-parameter model.
GPUS = 512
PARAMS = 13e9
BYTES_PER_PARAM_CHECKPOINT = 14  # bf16 weights 2 + fp32 master 4 + Adam m 4 + v 4
JOB_MTBF_HOURS = 16.0  # 7.9 h measured at 1,024 GPUs, scaled to 512 GPUs

# Steady read demand of the story job and of two contrast workloads.
STORY_SAMPLES_PER_GPU_S = 8
STORY_SAMPLE_KB = 200
STORY_FILES_PER_SAMPLE = 5
TEXT_TOKENS_PER_GPU_S = 5000
TEXT_BYTES_PER_TOKEN = 4
VIDEO_CLIPS_PER_GPU_S = 10
VIDEO_CLIP_MB = 3

# Checkpoint paths: (label, seconds the GPUs stop). Write rates are assumptions.
SINGLE_WRITER_GB_S = 1.5
SHARDED_AGGREGATE_GB_S = 30.0
ASYNC_SNAPSHOT_STALL_S = 1.0
BASELINE_INTERVAL_MIN = 30
FIXED_INTERVAL_MIN = 10

# Step times of the story: pure compute, before the fixes, after the fixes.
STEP_COMPUTE_S = 2.0
STEP_STARVED_S = 3.2
STEP_FIXED_S = 2.1
RUN_DAYS = 30

# Managed Lustre tiers are quoted per provisioned TB; write is up to half of read.
LUSTRE_WRITE_TO_READ = 0.5

# KV cache of the same 13B model when it serves requests (a Llama-2-13B-shaped
# decoder: 40 layers, 40 key-value heads of 128 values, bf16). The grouped-query
# variant keeps 8 key-value heads. All other numbers are assumptions.
KV_LAYERS = 40
KV_HEADS_FULL = 40
KV_HEADS_GROUPED = 8
KV_HEAD_DIM = 128
KV_BYTES_PER_VALUE = 2
GPU_HBM_GB = 80
WEIGHTS_GB = PARAMS * 2 / 1e9
CONTEXT_TOKENS = 8192
SHARED_PREFIX_TOKENS = 4000
EFFECTIVE_PREFILL_TFLOPS = 200.0  # sustained, well below peak
TIER_GB_S = (("host memory over PCIe", 50.0), ("one local NVMe drive", 7.0), ("shared file system, one client", 3.0))


def checkpoint_gb():
    """Size of one checkpoint in GB (decimal)."""
    return PARAMS * BYTES_PER_PARAM_CHECKPOINT / 1e9


def story_read_gb_s():
    """Steady read bandwidth of the story job, whole cluster, in GB/s."""
    return GPUS * STORY_SAMPLES_PER_GPU_S * STORY_SAMPLE_KB * 1e3 / 1e9


def story_file_opens_per_s():
    """File opens per second when every sample is several small files."""
    return GPUS * STORY_SAMPLES_PER_GPU_S * STORY_FILES_PER_SAMPLE


def text_read_gb_s():
    """Steady read bandwidth of a text pretraining job of the same size, GB/s."""
    return GPUS * TEXT_TOKENS_PER_GPU_S * TEXT_BYTES_PER_TOKEN / 1e9


def video_read_gb_s():
    """Steady read bandwidth of a video-clip job of the same size, GB/s."""
    return GPUS * VIDEO_CLIPS_PER_GPU_S * VIDEO_CLIP_MB * 1e6 / 1e9


def checkpoint_burst_gb_s(window_s=10.0):
    """Write bandwidth needed to land one checkpoint inside `window_s` seconds."""
    return checkpoint_gb() / window_s


def stall_seconds_single_writer():
    return checkpoint_gb() / SINGLE_WRITER_GB_S


def stall_seconds_sharded():
    return checkpoint_gb() / SHARDED_AGGREGATE_GB_S


def job_mtbf_seconds():
    return JOB_MTBF_HOURS * 3600.0


def overhead_fraction(cost_s, interval_s, mtbf_s=None):
    """First-order share of wall time lost to checkpoint cost plus rework.

    cost/interval is time spent checkpointing. interval/(2*MTBF) is the average
    work redone after a failure (half an interval, once per MTBF). Restart
    time is left out on purpose to keep the curve simple.
    """
    mtbf_s = job_mtbf_seconds() if mtbf_s is None else mtbf_s
    return cost_s / interval_s + interval_s / (2.0 * mtbf_s)


def young_interval_seconds(cost_s, mtbf_s=None):
    """Young's first-order optimum: sqrt(2 * cost * MTBF)."""
    mtbf_s = job_mtbf_seconds() if mtbf_s is None else mtbf_s
    return math.sqrt(2.0 * cost_s * mtbf_s)


def checkpoint_cases():
    """(label, stall seconds) for the three ways to write the same checkpoint."""
    return [
        ("rank 0 writes alone", stall_seconds_single_writer()),
        ("every node writes a shard", stall_seconds_sharded()),
        ("snapshot, then write in background", ASYNC_SNAPSHOT_STALL_S),
    ]


def data_wait_fraction(step_s, compute_s=STEP_COMPUTE_S):
    """Share of each step the GPUs spend waiting for data."""
    return 1.0 - compute_s / step_s


def useful_share(step_s, cost_s, interval_s):
    """Share of wall time spent computing: loader wait and checkpoint loss both come off."""
    return (STEP_COMPUTE_S / step_s) * (1.0 - overhead_fraction(cost_s, interval_s))


def gpu_hours_recovered():
    """GPU-hours per run recovered by the fixes, over RUN_DAYS days on all GPUs."""
    before = useful_share(STEP_STARVED_S, stall_seconds_single_writer(), BASELINE_INTERVAL_MIN * 60.0)
    after = useful_share(STEP_FIXED_S, ASYNC_SNAPSHOT_STALL_S, FIXED_INTERVAL_MIN * 60.0)
    return GPUS * RUN_DAYS * 24 * (after - before)


def lustre_tb_for_write(write_gb_s, read_mb_s_per_tb):
    """Provisioned TB needed so the write rate (half the read rating) meets `write_gb_s`."""
    read_gb_s = write_gb_s / LUSTRE_WRITE_TO_READ
    return read_gb_s * 1000.0 / read_mb_s_per_tb


def kv_bytes_per_token(kv_heads=KV_HEADS_FULL):
    """Bytes of KV cache one token adds: 2 (K and V) x layers x heads x head size x bytes."""
    return 2 * KV_LAYERS * kv_heads * KV_HEAD_DIM * KV_BYTES_PER_VALUE


def kv_gb(tokens, kv_heads=KV_HEADS_FULL):
    """KV cache of one sequence of `tokens` tokens, in GB (decimal)."""
    return tokens * kv_bytes_per_token(kv_heads) / 1e9


def sequences_in_hbm(tokens, kv_heads=KV_HEADS_FULL):
    """How many full-length sequences fit in HBM once the weights are loaded."""
    return int((GPU_HBM_GB - WEIGHTS_GB) // kv_gb(tokens, kv_heads))


def recompute_ms_per_token():
    """Prefill time per token if the cache is rebuilt: about 2 x parameters FLOPs."""
    return 2 * PARAMS / (EFFECTIVE_PREFILL_TFLOPS * 1e12) * 1e3


def load_ms_per_token(gb_s, kv_heads=KV_HEADS_FULL):
    """Time per token to read a saved cache back at `gb_s` GB/s."""
    return kv_bytes_per_token(kv_heads) / (gb_s * 1e9) * 1e3


def main():
    print("checkpoint size            %.0f GB" % checkpoint_gb())
    print("story steady read          %.2f GB/s" % story_read_gb_s())
    print("story file opens           %d per s" % story_file_opens_per_s())
    print("text steady read           %.3f GB/s" % text_read_gb_s())
    print("video steady read          %.1f GB/s" % video_read_gb_s())
    print("checkpoint burst (10 s)    %.1f GB/s" % checkpoint_burst_gb_s())
    for label, cost in checkpoint_cases():
        opt = young_interval_seconds(cost)
        print("%-36s stall %6.1f s  optimum every %5.1f min  overhead there %.2f%%" % (
            label, cost, opt / 60.0, 100 * overhead_fraction(cost, opt)))
    base = overhead_fraction(stall_seconds_single_writer(), BASELINE_INTERVAL_MIN * 60.0)
    for tier in (125, 500, 1000):
        print("lustre tier %4d MB/s per TB: %.0f TB for the 10 s checkpoint" % (tier, lustre_tb_for_write(checkpoint_burst_gb_s(), tier)))
    print("data wait before %.1f%%, after %.1f%%" % (100 * data_wait_fraction(STEP_STARVED_S), 100 * data_wait_fraction(STEP_FIXED_S)))
    before = useful_share(STEP_STARVED_S, stall_seconds_single_writer(), BASELINE_INTERVAL_MIN * 60.0)
    after = useful_share(STEP_FIXED_S, ASYNC_SNAPSHOT_STALL_S, FIXED_INTERVAL_MIN * 60.0)
    print("useful share before %.1f%%, after %.1f%%; recovered %.0f GPU-hours per %d days" % (100 * before, 100 * after, gpu_hours_recovered(), RUN_DAYS))
    print("kv per token: full %d KB, grouped %d KB" % (kv_bytes_per_token() // 1000, kv_bytes_per_token(KV_HEADS_GROUPED) // 1000))
    print("kv %d tokens: full %.1f GB, grouped %.2f GB; fit in HBM: %d vs %d" % (
        CONTEXT_TOKENS, kv_gb(CONTEXT_TOKENS), kv_gb(CONTEXT_TOKENS, KV_HEADS_GROUPED),
        sequences_in_hbm(CONTEXT_TOKENS), sequences_in_hbm(CONTEXT_TOKENS, KV_HEADS_GROUPED)))
    print("prefix %d tokens: full %.2f GB, grouped %.2f GB; recompute %.3f ms/token" % (
        SHARED_PREFIX_TOKENS, kv_gb(SHARED_PREFIX_TOKENS), kv_gb(SHARED_PREFIX_TOKENS, KV_HEADS_GROUPED), recompute_ms_per_token()))
    for name, bw in TIER_GB_S:
        print("  load from %-32s full %.3f  grouped %.3f ms/token" % (name, load_ms_per_token(bw), load_ms_per_token(bw, KV_HEADS_GROUPED)))
    print("per-node shard %.1f GB" % (checkpoint_gb() / (GPUS // 8)))
    print("baseline: every %d min, rank 0 alone: %.1f%% of wall time" % (BASELINE_INTERVAL_MIN, 100 * base))


if __name__ == "__main__":
    main()
