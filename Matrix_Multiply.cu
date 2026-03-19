// Optimize(?) the multiplying of two square matrices

#include <iostream>
#include <math.h>



__global__
void matrix_multiply(int N, float *res, float *x, float*y) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float elem = 0;
            for (int k = 0; k < N; k++) {
                elem += x[i * N + k] * y[k * N + j];
            }
            res[i * N + j] =  elem;
            // printf("%f ", elem);
        }
        // printf("\n");
    }
    // printf("End function\n");

}


// try with more threads and blocks! 256 threads per block?
__global__
void matrix_multiply_gpu(int N, float *res, float *x, float*y) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int row_stride = gridDim.x;
    int col_stride = blockDim.x;
    for (int i = row; i < N; i+=row_stride) {
        for (int j = col; j < N; j+=col_stride) {
            float elem = 0;
            for (int k = 0; k < N; k++) {
                elem += x[i * N + k] * y[k * N + j];
            }
            res[i * N + j] =  elem;
            // printf("%f ", elem);
        }
        // printf("\n");
    }
    // printf("End function\n");

}


void print_matrix(int N, float *mat) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%f ", mat[i * N + j]);
        }
        printf("\n");
    }
    printf("\n");
}

int main(void) {

    int N = 1 << 10; // This is probably more than big enough
    // Declare and initialize two matrices
    float *res, *x, *y; // Save in contiguous block
    cudaMallocManaged(&res, sizeof(float) * N * N);
    cudaMallocManaged(&x, sizeof(float) * N * N);
    cudaMallocManaged(&y, sizeof(float) * N * N);

    for (int i = 0; i < N*N; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
        res[i] = 0.0;
    }

    int block_size = 1;
    int num_blocks = 1;
   

    block_size = 128;
    num_blocks = (N*N + block_size - 1) / block_size;

    cudaMemPrefetchAsync(x, sizeof(float) * N * N, cudaMemLocation {cudaMemLocationTypeDevice, 0}, 0);
    cudaMemPrefetchAsync(y, sizeof(float) * N * N, cudaMemLocation {cudaMemLocationTypeDevice, 0}, 0);
    cudaMemPrefetchAsync(res, sizeof(float) * N * N, cudaMemLocation {cudaMemLocationTypeDevice, 0}, 0);
    
    matrix_multiply_gpu<<<num_blocks, block_size>>>(N, res, x, y);

    cudaDeviceSynchronize();

    int maxError = 0;
    for (int i = 0; i < N * N; i++) {
        maxError = fmax(maxError, fabs(res[i] - N * 2));
    }

    std::cout << "Max error gpu fast: " << maxError << std::endl;



    cudaFree(x);
    cudaFree(y);
    cudaFree(res);


}