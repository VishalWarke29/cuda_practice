#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <stdbool.h>
#include <math.h>
#include <cuda_runtime.h>

#define N 10000000  // 10 million
#define BLOCK_SIZE 256

void vector_add_cpu(float *a, float *b, float *c, int n) {
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

__global__ void vector_add_gpu(float *a, float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

void init_vector(float *vec, int n) {
    for (int i = 0; i < n; i++) vec[i] = (float)rand() / RAND_MAX;
}

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
    float *h_a, *h_b, *h_c_cpu, *h_c_gpu;
    float *d_a, *d_b, *d_c;
    size_t size = (size_t)N * sizeof(float);

    // Host alloc
    h_a = (float*)malloc(size);
    h_b = (float*)malloc(size);
    h_c_cpu = (float*)malloc(size);
    h_c_gpu = (float*)malloc(size);
    if (!h_a || !h_b || !h_c_cpu || !h_c_gpu) {
        fprintf(stderr, "Host malloc failed\n");
        return 1;
    }

    // Init
    srand((unsigned)time(NULL));
    init_vector(h_a, N);
    init_vector(h_b, N);

    // Device alloc
    if (cudaMalloc(&d_a, size) != cudaSuccess ||
        cudaMalloc(&d_b, size) != cudaSuccess ||
        cudaMalloc(&d_c, size) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed\n");
        return 1;
    }

    // H2D
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    // Launch config
    int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Warm-up
    printf("Performing warm-up runs...\n");
    for (int i = 0; i < 3; i++) {
        vector_add_cpu(h_a, h_b, h_c_cpu, N);
        vector_add_gpu<<<num_blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, N);
        cudaDeviceSynchronize();
    }

    // CPU timing
    printf("Benchmarking CPU implementation...\n");
    double cpu_total = 0.0;
    for (int i = 0; i < 20; i++) {
        double t1 = get_time();
        vector_add_cpu(h_a, h_b, h_c_cpu, N);
        double t2 = get_time();
        cpu_total += t2 - t1;
    }
    double cpu_avg = cpu_total / 20.0;

    // GPU timing
    printf("Benchmarking GPU implementation...\n");
    double gpu_total = 0.0;
    for (int i = 0; i < 20; i++) {
        double t1 = get_time();
        vector_add_gpu<<<num_blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, N);
        cudaDeviceSynchronize();
        double t2 = get_time();
        gpu_total += t2 - t1;
    }
    double gpu_avg = gpu_total / 20.0;

    // Results
    printf("CPU average time: %.3f ms\n", cpu_avg * 1000.0);
    printf("GPU average time: %.3f ms\n", gpu_avg * 1000.0);
    printf("Speedup: %.2fx\n", cpu_avg / gpu_avg);

    // Verify
    cudaMemcpy(h_c_gpu, d_c, size, cudaMemcpyDeviceToHost);
    bool correct = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c_cpu[i] - h_c_gpu[i]) > 1e-5f) { correct = false; break; }
    }
    printf("Results are %s\n", correct ? "correct" : "incorrect");

    // Cleanup
    free(h_a); free(h_b); free(h_c_cpu); free(h_c_gpu);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return 0;
}
