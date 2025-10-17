#include <cstdio>
#include <cuda_runtime.h>

__global__ void add_scalar(float* x, float val, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) x[i] += val;
}

void CUDACHECK(cudaError_t e){ if(e!=cudaSuccess){ fprintf(stderr,"CUDA error %s\n", cudaGetErrorString(e)); exit(1);} }

void host_callback(void* data){
    printf("[Host callback] GPU operation completed.\n");
}

int main(){
    const int N = 1<<20;
    float *dA, *dB;
    CUDACHECK(cudaMalloc(&dA, N*sizeof(float)));
    CUDACHECK(cudaMalloc(&dB, N*sizeof(float)));
    CUDACHECK(cudaMemset(dA, 0, N*sizeof(float)));
    CUDACHECK(cudaMemset(dB, 0, N*sizeof(float)));

    cudaStream_t s1, s2;
    CUDACHECK(cudaStreamCreate(&s1));
    CUDACHECK(cudaStreamCreate(&s2));

    cudaEvent_t e1;
    CUDACHECK(cudaEventCreate(&e1));

    dim3 block(256);
    dim3 grid((N+block.x-1)/block.x);

    // Stream 1: run kernel then record event and host-callback
    add_scalar<<<grid, block, 0, s1>>>(dA, 2.0f, N);
    CUDACHECK(cudaEventRecord(e1, s1));
    CUDACHECK(cudaLaunchHostFunc(s1, host_callback, nullptr));

    // Stream 2: wait on event from stream 1, then run its own kernel
    CUDACHECK(cudaStreamWaitEvent(s2, e1, 0));
    add_scalar<<<grid, block, 0, s2>>>(dB, 1.0f, N);

    // Sync both streams
    CUDACHECK(cudaStreamSynchronize(s1));
    CUDACHECK(cudaStreamSynchronize(s2));

    // Cleanup
    CUDACHECK(cudaEventDestroy(e1));
    CUDACHECK(cudaFree(dA));
    CUDACHECK(cudaFree(dB));
    CUDACHECK(cudaStreamDestroy(s1));
    CUDACHECK(cudaStreamDestroy(s2));
    printf("Done.\n");
    return 0;
}
