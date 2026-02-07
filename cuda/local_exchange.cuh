#include "stream_manager.h"
#include "utils/helper_cuda.h"
#include "utils/fmoe_utils.h"

__global__
void assign_pos_kernel(int* cum_count, const long* gate, long* pos,
        size_t numel, size_t topk) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x; // 标识当前线程处理的输入样本
    if (idx < numel) {
        long gate_idx = gate[idx]; // 获取当前索引对应的专家编号
        if (gate_idx > -1) {
            // cum_count*    数组记录了每个专家的输入样本累积计数 
            // p             表示当前输入样本在专家中的位置
            // pos*          数组记录了每个输入样本在专家中的位置
            int p = atomicSub(cum_count + gate_idx, 1);
            pos[p - 1] = (long)idx;
        }
    }
}

void fmoe_cuda_assign_pos_impl(
        int* cum_count, const long* gate, long* pos,
        const size_t batch_size, const size_t topk,
        CudaStreamManager* smgr) {
    size_t numel = batch_size * topk;
    assign_pos_kernel
        <<<CEIL(numel, 256), 256, 0, smgr->torchStream()>>>
        (cum_count, gate, pos, numel, topk);
}

#define PERTHREAD_EXPERTS 256

#ifdef FMOE_USE_HIP
#define WARP_SIZE 64
#else
#define WARP_SIZE 32
#endif

__global__
void expert_count_kernel(const long* gate_idx, int* expert_count,
        const size_t batch_size, const size_t n_expert) {
    /*
    在CUDA编程模型中，GPU上的并行计算由网格（grid）和块（block）组成;
    每个网格包含多个块，每个块包含多个线程;
    
    这里每个线程块处理一部分专家: 
    PERTHREAD_EXPERTS 定义了每个块处理的专家数量
    expert_min 和 expert_max 确定了当前块处理的专家范围
    */ 
    int res_tmp[PERTHREAD_EXPERTS] = {0};
    long expert_min = blockIdx.x * PERTHREAD_EXPERTS;
    long expert_max = expert_min + PERTHREAD_EXPERTS;
    if (expert_max > n_expert) {
        expert_max = n_expert;
    }
    // 每个线程块处理一部分输入数据
    // 如果 gate索引 在当前块处理的专家范围内, 在 res_tmp数组 中记录这个专家接收到的token数量
    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        long idx = gate_idx[i];
        if (idx == -1) {
            continue;
        }
        if (idx < expert_min || idx >= expert_max) {
            continue;
        }
        res_tmp[idx - expert_min] += 1;
    }
    // 每个线程在 res_tmp 中记录的结果，需要汇总到全局内存中的 expert_count数组
    for (int i = expert_min; i < expert_max; ++i) {
        int x = res_tmp[i - expert_min];
#pragma unroll
        for (int j = 1; j < WARP_SIZE; j <<= 1) {
#ifdef FMOE_USE_HIP
            x = x + __shfl_down(x, j);
#else
            x = x + __shfl_down_sync(-1u, x, j); //用于在一个warp（32个线程）内交换数据
#endif
        }
        if (threadIdx.x % WARP_SIZE == 0) {
            atomicAdd(expert_count + i, x); // 汇总到全局内存中的 expert_count数组
        }
    }
}

void fmoe_cuda_expert_count_impl(
        const long* gate_idx, int* expert_count,
        const size_t batch_size, const size_t n_expert,
        CudaStreamManager* smgr) {
    expert_count_kernel
        <<<CEIL(n_expert, PERTHREAD_EXPERTS), 256, 0, smgr->torchStream()>>>
        (gate_idx, expert_count, batch_size, n_expert);
}
