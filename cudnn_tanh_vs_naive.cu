#include <cstdio>
#include <vector>
#include <cmath>
#include <functional>      // <-- this was missing!
#include <cuda_runtime.h>
#include <cudnn.h>

#define CHECK_CUDA(x) do{auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e)); exit(1);} }while(0)
#define CHECK_CUDNN(x) do{auto s=(x); if(s!=CUDNN_STATUS_SUCCESS){fprintf(stderr,"cuDNN %s\n",cudnnGetErrorString(s)); exit(1);} }while(0)

__global__ void tanh_naive(float* y, const float* x, int n){
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i] = tanhf(x[i]);
}

float gputime(const std::function<void()>& f){
    cudaEvent_t a,b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    CHECK_CUDA(cudaEventRecord(a));
    f();
    CHECK_CUDA(cudaEventRecord(b));
    CHECK_CUDA(cudaEventSynchronize(b));
    float ms=0;
    CHECK_CUDA(cudaEventElapsedTime(&ms,a,b));
    CHECK_CUDA(cudaEventDestroy(a));
    CHECK_CUDA(cudaEventDestroy(b));
    return ms;
}

int main(){
    int N=64, C=32, H=224, W=224;
    size_t elems = (size_t)N*C*H*W;

    std::vector<float> hx(elems), hy_ref(elems), hy_dnn(elems);
    for(size_t i=0;i<elems;++i) hx[i] = (float)((int)i%11 - 5)/5.0f;

    float *dx,*dy0,*dy1;
    CHECK_CUDA(cudaMalloc(&dx, elems*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy0, elems*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy1, elems*sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), elems*sizeof(float), cudaMemcpyHostToDevice));

    dim3 blk(256);
    dim3 grd((elems+blk.x-1)/blk.x);
    for(int i=0;i<3;++i) tanh_naive<<<grd,blk>>>(dy0, dx, elems);
    CHECK_CUDA(cudaDeviceSynchronize());

    float ms_naive = gputime([&](){
        tanh_naive<<<grd,blk>>>(dy0, dx, elems);
        cudaDeviceSynchronize();
    });

    cudnnHandle_t h;
    CHECK_CUDNN(cudnnCreate(&h));
    cudnnTensorDescriptor_t td;
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&td));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(td, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W));

    cudnnActivationDescriptor_t act;
    CHECK_CUDNN(cudnnCreateActivationDescriptor(&act));
    CHECK_CUDNN(cudnnSetActivationDescriptor(act, CUDNN_ACTIVATION_TANH, CUDNN_PROPAGATE_NAN, 0.0));

    const float alpha=1.f, beta=0.f;
    for(int i=0;i<3;++i)
        CHECK_CUDNN(cudnnActivationForward(h, act, &alpha, td, dx, &beta, td, dy1));
    CHECK_CUDA(cudaDeviceSynchronize());

    float ms_dnn = gputime([&](){
        CHECK_CUDNN(cudnnActivationForward(h, act, &alpha, td, dx, &beta, td, dy1));
        cudaDeviceSynchronize();
    });

    CHECK_CUDA(cudaMemcpy(hy_ref.data(), dy0, elems*sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy_dnn.data(), dy1, elems*sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff=0.0;
    for(size_t i=0;i<elems;++i){
        double d = fabs((double)hy_ref[i] - (double)hy_dnn[i]);
        if(d>maxdiff) maxdiff=d;
    }

    printf("Naive CUDA tanh: %.3f ms\n", ms_naive);
    printf("cuDNN tanh:     %.3f ms\n", ms_dnn);
    printf("Max abs diff:   %.3g\n", maxdiff);

    cudnnDestroyActivationDescriptor(act);
    cudnnDestroyTensorDescriptor(td);
    cudnnDestroy(h);
    cudaFree(dx);
    cudaFree(dy0);
    cudaFree(dy1);
    return 0;
}
