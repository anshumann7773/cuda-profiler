// A second set of slow kernels, closer to real programs. The profiler's rules were
// improved with the kernels in slow.cu, so those cannot show how good the rules are.
// The expected reasons below were written down before the first measurement.
//     python tools/check_reasons.py profile_unseen examples/unseen.cu
#include "common.h"

struct Particle { float x, y, z, speed_x, speed_y, speed_z, mass, charge; };
struct Cell { float parts[16]; };

// Changes one field of eight.
// Expected: Scattered memory access
__global__ void heavier_particles(Particle* particles) { particles[thread_number()].mass += 1.f; }

// Collects numbers from random places, like multiplying with a sparse matrix.
// Expected: Scattered memory access
__global__ void sparse_gather(float* a, const float* from, const int* places) {
    const int i = thread_number();
    a[i] += from[places[i]];
}

// Counts how often each value occurs. Nine of ten values are zero.
// Expected: Atomic operations on one address
__global__ void count_values(int* counts, const int* random) {
    const int number = random[thread_number()];
    atomicAdd(&counts[number % 10 ? 0 : number / 10 % 256], 1);
}

// Halves even numbers and triples odd ones until 1 is reached. Neighbouring numbers
// need very different numbers of steps.
// Expected: Threads of a warp do different things
__global__ void collatz(int* a) {
    unsigned long long number = thread_number() + 1;
    int steps = 0;
    for (; number != 1; ++steps) number = number % 2 ? 3 * number + 1 : number / 2;
    a[thread_number()] = steps;
}

// Each block works through one list. The first is twice as long as the second, three
// times as long as the third, and so on.
// Expected: Uneven blocks
__global__ void lists(float* a, int longest) {
    const int i = thread_number();
    float x = i * 1e-9f;
    for (int k = 0; k < longest / int(blockIdx.x + 1); ++k) x = x * x + 0.3f;
    a[i] = x;
}

// Follows chains that fit into the L2 cache, with one warp per processor.
// Expected: Waiting for single answers
__global__ void short_chains(int* a, int steps) {
    unsigned place = thread_number() * 4099;
    for (int k = 0; k < steps; ++k) place = (a[place % (1 << 19)] + place * 5 + 1) % (1 << 19);
    a[(1 << 19) + thread_number()] = place;
}

// Shifts and XORs only.
// Expected: Limited by calculating: integer
__global__ void random_numbers(int* a, int rounds) {
    unsigned x = thread_number() + 1;
    for (int k = 0; k < rounds; ++k) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    a[thread_number()] = x;
}

// Expected: Limited by calculating: special functions
__global__ void inverse_roots(float* a, int rounds) {
    float x = thread_number() + 1.f, y = x + 1.f;
    for (int k = 0; k < rounds; ++k) {
        x = rsqrtf(x + 1.5f);
        y = rsqrtf(y + 2.5f);
    }
    a[thread_number()] = x + y;
}

// Looks up numbers in a table that every block keeps in shared memory.
// Expected: Limited by the first cache and shared memory
__global__ void table_lookups(float* a, int rounds) {
    __shared__ float table[1024];
    for (int k = threadIdx.x; k < 1024; k += BLOCK) table[k] = k;
    __syncthreads();
    const int i = thread_number();
    float sum = 0;
    for (int k = 0; k < rounds; ++k)
        sum += table[(i + k) & 1023] + table[(i + 3 * k) & 1023] + table[(i ^ k) & 1023];
    a[i] = sum;
}

// A short vector, but many launches.
// Expected: Too short
__global__ void add_short_vectors(float* a, const float* b) {
    const int i = thread_number();
    a[i] += 2.f * b[i];
}

// Each block sorts its numbers by comparing neighbours, and waits after every round.
// Expected: Threads wait for each other
__global__ void sort_in_blocks(int* a, const int* random) {
    __shared__ int numbers[BLOCK];
    const int t = threadIdx.x;
    numbers[t] = random[thread_number()];
    for (int round = 0; round < BLOCK; ++round) {
        __syncthreads();
        if (t % 2 == round % 2 && t + 1 < BLOCK && numbers[t] > numbers[t + 1]) {
            const int larger = numbers[t];
            numbers[t] = numbers[t + 1];
            numbers[t + 1] = larger;
        }
    }
    __syncthreads();
    a[thread_number()] = numbers[t];
}

// Mixes each pixel with its four neighbours.
// Expected: Limited by the speed of the GPU's memory
__global__ void blur(float* a, const float* b, int width) {
    const int i = thread_number();
    if (i < width || i >= N - width) return;
    a[i] = 0.5f * b[i] + 0.125f * (b[i - 1] + b[i + 1] + b[i - width] + b[i + width]);
}

// Each thread has a table of its own, too big for registers.
// Expected: Out of registers
__global__ void own_tables(float* a, int rounds) {
    float table[256];
    const int i = thread_number();
    for (int k = 0; k < 256; ++k) table[k] = i ^ k;
    for (int k = 0; k < rounds; ++k) table[(i + 5 * k) & 255] += table[(i + 11 * k) & 255];
    float sum = 0;
    for (int k = 0; k < 256; ++k) sum += table[k];
    a[i] = sum;
}

// Eight long rows, and one block for each.
// Expected: Too few blocks
__global__ void eight_rows(float* a, const float* b, int columns) {
    __shared__ float sums[BLOCK];
    float sum = 0;
    for (int k = threadIdx.x; k < columns; k += BLOCK) sum += b[blockIdx.x * columns + k];
    sums[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int k = 1; k < BLOCK; ++k) sum += sums[k];
    a[blockIdx.x] = sum;
}

// Adds up the fields of a struct, one load for each.
// Expected: Many small loads
__global__ void add_up_cells(float* a, const Cell* cells) {
    float sum = 0;
    for (int k = 0; k < 16; ++k) sum += cells[thread_number()].parts[k];
    a[thread_number()] = sum;
}

int main(int argc, char** argv) {
    Example run(argc, argv);
    float *a = run.a, *b = run.b, *c = run.c;
    int *results = reinterpret_cast<int*>(a), *random = reinterpret_cast<int*>(c);
    {
        std::vector<int> numbers(N);
        unsigned x = 1;
        for (int& number : numbers) {
            x ^= x << 13, x ^= x >> 17, x ^= x << 5;
            number = x % N;
        }
        CHECK(cudaMemcpy(c, numbers.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    }

    const int blocks = N / BLOCK;
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        // The kernels leave their results in a. These two read them as addresses.
        CHECK(cudaMemset(a, 0, N * sizeof(float)));
        if (run.chosen("short_chains")) short_chains<<<40, 32>>>(results, 20000);
        if (run.chosen("count_values")) count_values<<<blocks / 8, BLOCK>>>(results, random);

        if (run.chosen("heavier_particles")) heavier_particles<<<blocks / 8, BLOCK>>>(reinterpret_cast<Particle*>(b));
        if (run.chosen("sparse_gather")) sparse_gather<<<blocks, BLOCK>>>(a, b, random);
        if (run.chosen("collatz")) collatz<<<blocks / 32, BLOCK>>>(results);
        if (run.chosen("lists")) lists<<<100, BLOCK>>>(a, 1 << 20);
        if (run.chosen("random_numbers")) random_numbers<<<blocks / 8, BLOCK>>>(results, 512);
        if (run.chosen("inverse_roots")) inverse_roots<<<blocks / 8, BLOCK>>>(a, 256);
        if (run.chosen("table_lookups")) table_lookups<<<blocks / 32, BLOCK>>>(a, 512);
        if (run.chosen("sort_in_blocks")) sort_in_blocks<<<blocks / 8, BLOCK>>>(results, random);
        if (run.chosen("blur")) blur<<<blocks, BLOCK>>>(a, b, 8192);
        if (run.chosen("own_tables")) own_tables<<<2048, BLOCK>>>(a, 256);
        if (run.chosen("eight_rows")) eight_rows<<<8, BLOCK>>>(a, b, N / 8);
        if (run.chosen("add_up_cells")) add_up_cells<<<blocks / 16, BLOCK>>>(a, reinterpret_cast<const Cell*>(b));
    }
    if (run.chosen("add_short_vectors"))
        for (int repeat = 0; repeat < 1000; ++repeat) add_short_vectors<<<4, BLOCK>>>(a, b);
}
