# Chapter 7, "Storage and Data Pipeline Architecture"
# Section: Measuring the storage tax
# Two fio tests: one imitates a checkpoint write, the other many small reads.
# Needs fio. Run on a GPU node, not a login node. The /lustre/scratch and
# /lustre/dataset directories are the chapter's example paths: point them at
# your own mounts. The first test writes real data, so check free space first.

# Checkpoint-shaped write: large sequential blocks, several writers, bypass the page cache
fio --name=ckpt-write --directory=/lustre/scratch --rw=write --bs=1M \
    --size=10G --numjobs=8 --direct=1 --ioengine=libaio --iodepth=32 --group_reporting

# Small-file read: many tiny files, random order, like an unpacked dataset
fio --name=small-read --directory=/lustre/dataset --rw=randread --bs=4k \
    --nrfiles=1000 --filesize=64k --numjobs=8 --direct=1 --ioengine=io_uring \
    --iodepth=16 --runtime=60 --time_based --group_reporting
