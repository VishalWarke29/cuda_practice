#include <cstdio>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK_CUDA(x) do{auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e)); exit(1);} }while(0)
#define CHECK_CUBLAS(x) do{auto s=(x); if(s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS error %d\n",s); exit(1);} }while(0)

__host__ void cpu_gemm_row_major(const float* A, const float* B, float* C, int M,int N,int K){
    // C = A(MxK) * B(KxN) (row-major)
    for(int i=0;i<M;++i)
      for(int j=0;j<N;++j){
        float acc=0.f;
        for(int k=0;k<K;++k) acc += A[i*K+k]*B[k*N+j];
        C[i*N+j]=acc;
      }
}

int main(){
    int M=3, K=4, N=2; // A: 3x4, B: 4x2, C: 3x2
    std::vector<float> hA(M*K), hB(K*N), hC(M*N), hRef(M*N);
    for(int i=0;i<M*K;++i) hA[i]=float(i+1);
    for(int i=0;i<K*N;++i) hB[i]=float(i+1);

    cpu_gemm_row_major(hA.data(), hB.data(), hRef.data(), M,N,K);

    float *dA,*dB,*dC;
    CHECK_CUDA(cudaMalloc(&dA,sizeof(float)*M*K));
    CHECK_CUDA(cudaMalloc(&dB,sizeof(float)*K*N));
    CHECK_CUDA(cudaMalloc(&dC,sizeof(float)*M*N));
    CHECK_CUDA(cudaMemcpy(dA,hA.data(),sizeof(float)*M*K,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB,hB.data(),sizeof(float)*K*N,cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // Row-major trick: compute C = A*B as column-major GEMM by swapping
    // We do: C^T = B^T * A^T (so call cublasSgemm with N,N and shapes N x M, K)
    float alpha=1.f, beta=0.f;
    // ldB = N, ldA = K, ldC = N for the transposed view
    CHECK_CUBLAS(cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        dB, N,
        dA, K,
        &beta,
        dC, N)); // dC stores row-major C due to the trick

    CHECK_CUDA(cudaMemcpy(hC.data(), dC, sizeof(float)*M*N, cudaMemcpyDeviceToHost));

    // Compare
    int mism=0;
    for(int i=0;i<M*N;++i){
        if (fabs(hC[i]-hRef[i])>1e-4) mism++;
    }
    printf("SGEMM match? %s\n", mism? "NO":"YES");

    // (Optional) quick print
    for(int i=0;i<M;++i){
      for(int j=0;j<N;++j) printf("%6.1f ", hC[i*N+j]);
      printf("\n");
    }

    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
