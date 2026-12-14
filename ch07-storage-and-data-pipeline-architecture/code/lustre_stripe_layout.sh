# Chapter 7, "Storage and Data Pipeline Architecture"
# Section: Parallel file systems and the small-file problem
# Sets and checks the Lustre stripe layout of a directory.
# Needs the lfs tool from the Lustre client, on a node that mounts a Lustre
# file system. /data/shards is the chapter's example path.

# Spread new files in this directory over 4 OSTs, in 4 MB stripes
lfs setstripe -c 4 -S 4M /data/shards

# Check what a file or directory actually got
lfs getstripe /data/shards
