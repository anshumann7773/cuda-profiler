# 3. Three real programs

The kernels in `slow.cu` were written to be slow. These three programs were written to be fast, so finding something in them is harder. All measured on a Tesla T4, one run each. The [printed output](../results/projects_t4.txt) and the full [report pages](../results/projects) are in this repository.

## The fluid simulator

[gpu-fluid-sim](https://github.com/anshumann7773/gpu-fluid-sim) has four versions of the same calculation, each faster than the one before. MLUPS are million cells updated per second.

| Version | MLUPS | Memory busy | Memory speed | Main reason |
|---|---:|---:|---:|---|
| naive | 1,498 | 81% and 83% | 260 and 256 GB/s | the memory's speed |
| fused, array of structs | 1,679 | 79% | 233 GB/s | many small loads |
| fused | 2,984 | 83% | 263 GB/s | the memory's speed |
| two steps at once | 4,671 | 80% | 256 GB/s | the memory's speed |

- **The memory was never idle, not even in the slowest version.** It moves about 260 GB/s in three of them. The later versions are faster because they move fewer bytes per cell, not because they use the memory better.
- **The array of structs is found without knowing the code.** The threads use 13% of the bytes they touch. That is 4 of 32: each thread reads one number, and its neighbour's number is in another piece of memory.
- **The report shows where it ends.** The float units are only 10% to 18% busy. Faster arithmetic would bring nothing here.

## The language model

[cuda-llm-engine](https://github.com/anshumann7773/cuda-llm-engine) has a simple first version and a fast one. Both wrote 60 tokens with SmolLM2-135M.

**First version:** 34,953 launches. 76% of the kernel time goes to three sizes of `matmul` with 1, 3 or 6 blocks for 40 processors. The profiler's advice is to split the work into more blocks. The fast version had already done that, and got much faster.

**Fast version:** one kernel, `compute_token`, does everything for a token and takes 95% of the time. The engine's documentation tried three ideas about where the time goes, rejected all of them and left the question open. The profiler gives an answer: **58% of the time, the threads wait at a barrier.**

The first of the three ideas was the barrier, and a test had shown that an empty one takes 1 microsecond, about 8% in total. Both numbers can be right. The test measured what a barrier costs when everyone arrives together. In the real kernel they do not, because the work is uneven.

**What came of it:** the profiler shows where threads wait, but not who they wait for. A guess was that tables with 576 rows keep only 18 of 40 blocks busy. Dividing the rows evenly brought 6% at most. Reading the clock at each step of the kernel then showed the main cause: only 9 of the 40 blocks calculated attention, and the others waited. Adding up numbers within a block, with a barrier after each of 10 rounds, was the second. With both repaired, and the weights requested a little earlier:

| Under the profiler | Before | After |
|---|---:|---:|
| Time for one token | 2.04 ms | 1.47 ms |
| Waiting at a barrier | 58% | 37% |
| Memory busy | 35% | 44% |

Without the profiler, the engine went from 525 to 650 tokens per second. The engine's [part 8](https://github.com/anshumann7773/cuda-llm-engine/blob/main/docs/08-finding-the-lost-time.md) tells the whole story.

## The compiler

[cuda-ai-compiler](https://github.com/anshumann7773/cuda-ai-compiler) generates kernels for the same model, either many small ones or one large one.

| | Many kernels | One kernel |
|---|---:|---:|
| Launches for the whole run | 23,760 | 691 |
| Tokens per second | 280 | 332 |
| GPU without work | 28% | 23% |

- **Many kernels:** most run for 2 to 7 microseconds, which is about as long as starting one takes. That is the reason for the version with one.
- **One kernel:** threads spend 59% of their time waiting for data, but the memory is only 49% busy. Each quarter of a processor has 4 groups of threads. The language model's own kernel has 8. So there are few requests on the way. Clock readings inside the kernel later showed one cause: the processors were busy only 47% of the time, partly because all small steps started at the same block.

Copies look important in the last two programs (16% to 18%). Most of this is loading the model at the start. In a longer run, the share would be smaller.

## What these programs taught the profiler

- The first version called the fluid simulator's kernels "too short", although they run for 200 microseconds. See [how long does it take to start a kernel](02-how-it-explains.md#how-long-does-it-take-to-start-a-kernel).
- `matmul` runs with many different sizes. Taking them together hid that only the small ones have too few blocks. Now each size has its own line.
- Inside one large kernel, the profiler finds the lines where threads wait, but not which block is late. Measuring the time of each step inside the kernel is still needed.
- The rules look at each kernel alone. They cannot say "join these kernels". A person has to see that in a list of 20 short ones.

## Questions

1. Two versions of a kernel use the memory at the same speed, but one is three times faster. How is that possible?
2. An empty barrier takes 1 microsecond. Why can a kernel with 152 barriers per token still wait at them for more than half of its time?
3. Why does joining many small kernels into one help, and what gets harder?
4. The memory is 49% busy and threads wait for it 59% of the time. Why could more threads help, and when would they stop helping?
