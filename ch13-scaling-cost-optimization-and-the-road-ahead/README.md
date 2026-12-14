# Chapter 13: Scaling, Cost Optimization, and the Road Ahead

## Summary

This chapter puts a price on the cluster the book has been building: 64 servers with 512 GPUs. It first prices a GPU-hour that merely exists, from hardware spread over its life, power and cooling, and people and support, and arrives at $1.60 under stated assumptions. It then divides that price by the share of hours that turn into training progress. Three losses sit between a paid hour and a useful one: availability, occupancy, and job efficiency. Before the fixes from earlier chapters, a useful hour cost $4.54; afterwards it costs $2.03, with nothing new bought.

The same model is then used to make decisions: how many GPUs to give one job, when owning beats renting or reserving, where spot capacity fits, and what a fourfold expansion changes in power, failure rate, and scaling efficiency. The chapter compares scaling up, out, and across sites, explains why a tightly coupled job usually stays inside one site, and closes with habits for surviving yearly hardware generations, a dated snapshot of technologies to watch, and a one-page roadmap. Every number is an illustrative assumption, not a quote or a measurement.

## What you will learn

- Build the all-in price of a GPU-hour from hardware, power, and support costs
- Turn a paid hour into a cost per useful hour using availability, occupancy, and job efficiency
- Choose a job size by weighing days saved against dollars added
- Find the break-even point between owning and renting, and judge where spot capacity fits
- Work out what a fourfold expansion does to power, failure rate, checkpoint loss, and bandwidth per GPU
- Plan for new hardware generations by designing around the layers that last longest
- Write a short roadmap that ties each decision to its evidence

## Code in this folder

All files are in [`code/`](code/). The chapter has one code listing; the other files are the model behind the chapter's numbers and its tests.

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `code/gpu_hour_cost.py` | The chapter's listing: the price of a paid GPU-hour and the cost per useful hour before and after the fixes | `python3 gpu_hour_cost.py` | Python 3 standard library only |
| `code/cost_math.py` | The full model behind every number in the chapter: cost stack, recovery steps, run time and cost by job size, own-versus-rent break-even, expansion power and failures, bandwidth per GPU at each step out | `python3 cost_math.py` | Python 3 standard library only; needs `storage_math.py` beside it |
| `code/storage_math.py` | A copy of the Chapter 7 storage model. `cost_math.py` imports it for job efficiency and for the failure and checkpoint formulas | `python3 storage_math.py` | Python 3 standard library only |
| `code/test_cost_math.py` | Unit tests that pin the model to the numbers printed in the chapter | `python3 -m unittest -v test_cost_math` (from inside `code/`) | Python 3 standard library only |

`gpu_hour_cost.py` is kept exactly as the chapter prints it, with a header comment added. The chapter shows its output, and running the file reproduces it:

```console
paid $1.60
before 35.3% useful, $4.54
after  79.1% useful, $2.03
```

Notes on the model script:

- `cost_math.py` is the script the chapter's model lives in, renamed for this folder. Its import of the Chapter 7 model and the test's import path were changed so that everything runs from `code/` with no other setup.
- `storage_math.py` here is an unchanged copy of the file in the [Chapter 7 folder](../ch07-storage-and-data-pipeline-architecture/code/). It is duplicated on purpose so that this folder stands alone. If you change an assumption in one copy, change the other too.
- The chapter also names tools such as `nvidia-smi` inline, without a command listing. Nothing was saved for those.

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for key terms, questions, worked exercises, a hands-on lab, and answers.
