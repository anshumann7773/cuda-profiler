# CUDA profiler

Records what a CUDA program does on the GPU and says **why each kernel is slow** and what to change. The program does not have to be changed or compiled again.

```
$ python -m profiler run -- build/slow
Tesla T4: 504 ms, busy 97% of the time, 588 kernel launches

 32% scattered_reads       8 x 18.3 ms  Scattered memory access: most of what is fetched is never used
 15% few_threads           8 x 8.37 ms  Too few blocks: most of the GPU has nothing to do
 10% double_precision      8 x 5.79 ms  Limited by calculating: double precision
  9% different_paths       8 x 5.08 ms  Threads of a warp do different things
...
```

It also writes a page with the timeline, all measurements and the slowest source lines:

![The report page](docs/report.png)

## Does it find the right reason?

[slow.cu](examples/slow.cu) has 12 kernels. Each one is slow for one reason that is known in advance. [fixed.cu](examples/fixed.cu) does the same work after following the advice. Measured on a Tesla T4, total time of all launches:

| Kernel | Reason it found | Before | After | Faster |
|---|---|---:|---:|---:|
| `scattered_reads` | Scattered memory access | 146 ms | 8.71 ms | 16.8x |
| `few_threads` | Too few blocks | 67.0 ms | 10.1 ms | 6.6x |
| `double_precision` | Double precision | 46.3 ms | 1.11 ms | 41.6x |
| `different_paths` | Threads of a warp do different things | 40.7 ms | 5.55 ms | 7.3x |
| `big_local_array` | Out of registers | 38.3 ms | 0.167 ms | 229x |
| `many_barriers` | Threads wait for each other | 29.8 ms | 1.13 ms | 26.4x |
| `uneven_blocks` | Uneven blocks | 27.6 ms | 0.849 ms | 32.5x |
| `small_loads` | Many small loads | 6.42 ms | 3.55 ms | 1.8x |
| `one_counter` | Atomic operations on one address | 1.08 ms | 0.621 ms | 1.7x |
| `tiny` | Too short | 0.587 ms | 0.003 ms | 185x |
| `memory_speed` | Limited by the memory's speed | | | |
| `arithmetic` | Limited by calculating | | | |

The last two already use the hardware well, so there is nothing to repair. All 12 reasons are right. That is less than it sounds: the rules were improved on these same kernels until they were.

So there is a second test, [unseen.cu](examples/unseen.cu): 15 new kernels, each with the expected reason written down before the first run. **13 of 15 were right at the first try.** One of the two mistakes came from a counter that also treats a thread as waiting when only a single instruction is switched off for it. With a better counter it is [14 of 15](results/unseen_t4.txt). In the last one, `sort_in_blocks`, threads wait for each other and also do different things. The profiler names the second reason first.

The [three real programs](docs/03-three-real-programs.md) are another test. In one of them, a language model engine, the profiler's hint led to a version that writes 650 instead of 525 tokens per second.

## Are the numbers right?

[compare_ncu.py](tools/compare_ncu.py) measures the same launches with NVIDIA's own Nsight Compute. Of 85 numbers, half differ by less than 0.01%, and nine in ten by less than 2.5%. The largest difference is 10%, for a cache that was hardly used. Values close to zero are left out. This comparison also found a real mistake, see [how it records](docs/01-how-it-records.md).

## Try it

Without a GPU of your own: [open the notebook in Colab](https://colab.research.google.com/github/anshumann7773/cuda-profiler/blob/main/notebooks/colab.ipynb), choose a T4 GPU and run all cells.

On Linux with CUDA 13:

```
make
python -m profiler run --out profile -- ./your_program --its-options
python -m profiler compare profile_before profile_after
```

Compile your program with `-lineinfo` to see source lines. It runs three times and has to do the same work each time. `make check` tests the explaining part on real recordings and needs no GPU.

## How it works

1. [How it records](docs/01-how-it-records.md): getting into the program, hardware counters, sampling
2. [How it explains](docs/02-how-it-explains.md): from numbers to a reason
3. [Three real programs](docs/03-three-real-programs.md): a fluid simulator, a language model and a compiler

| Folder | Contents |
|---|---|
| `collector/` | C++ library on NVIDIA's CUPTI that CUDA loads into the program |
| `profiler/` | Python: timeline, rules, report |
| `examples/` | kernels that are slow for a known reason, repaired versions, and the 15 for the second test |
| `tests/` | tests, with two recordings from a T4 |
| `results/` | measured results, with [the full report](results/slow_t4.html) |

## Limits

- Tested on one GPU, a Tesla T4. Newer ones name some counters differently and use another way of sampling.
- One GPU per program.
- The thresholds in the rules are choices that worked on these examples, not laws.

I built this project with the help of an AI coding assistant. All speeds were measured on Colab's Tesla T4.
