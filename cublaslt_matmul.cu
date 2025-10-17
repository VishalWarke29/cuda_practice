#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <cublasLt.h>

#define CHECK_CUDA(x) do{auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e)); exit(1);} }while(0)
#define CHECK_Lt(x) do{auto s=(x); if(s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLASLt error %d\n",s); exit(1);} }while(0)

int main(){
    const int M=128, N=128, K=128; // multiples of 4
    std::vector<float> hA(M*K), hB(K*N), hC(M*N);
    for(int i=0;i<M*K;++i) hA[i]=float((i%13)-6);
    for(int i=0;i<K*N;++i) hB[i]=float((i%7)-3);

    float *dA,*dB,*dC; CHECK_CUDA(cudaMalloc(&dA,sizeof(float)*M*K));
    CHECK_CUDA(cudaMalloc(&dB,sizeof(float)*K*N));
    CHECK_CUDA(cudaMalloc(&dC,sizeof(float)*M*N));
    CHECK_CUDA(cudaMemcpy(dA,hA.data(),sizeof(float)*M*K,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB,hB.data(),sizeof(float)*K*N,cudaMemcpyHostToDevice));

    cublasLtHandle_t lt;
    CHECK_Lt(cublasLtCreate(&lt));

    cublasLtMatmulDesc_t opDesc;
    CHECK_Lt(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtMatrixLayout_t Adesc,Bdesc,Cdesc;
    // Row-major trick: we tell Lt we’re using row-major by setting the leading dims as row-major
    CHECK_Lt(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_32F, K, M, K)); // A: (M,K) row-major
    CHECK_Lt(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_32F, N, K, N)); // B: (K,N)
    CHECK_Lt(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, N, M, N)); // C: (M,N)

    float alpha = 1.f, beta = 0.f;
    CHECK_Lt(cublasLtMatmul(
        lt, opDesc,
        &alpha,
        dA, Adesc,
        dB, Bdesc,
        &beta,
        dC, Cdesc,
        dC, Cdesc,   // output D -> C
        nullptr, nullptr, 0, 0));

    CHECK_CUDA(cudaMemcpy(hC.data(), dC, sizeof(float)*M*N, cudaMemcpyDeviceToHost));
    printf("cuBLASLt matmul done. Example value C[0]=%.1f\n", hC[0]);

    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatmulDescDestroy(opDesc);
    cublasLtDestroy(lt);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
