#ifdef FMOE_USE_NCCL

#include <cstdlib>
#include <vector>
#include <nccl.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
// #include <cuda_runtime.h>
// #include "device_launch_parameters.h"
// #include "sm_20_atomic_functions.h"
#include "smart_schedule.h"
#include "status.h"

#include <vector>
#include <unordered_map>
// #include <mpi.h>


long pipeline_gran = -1;

int smart_sch_enabled = 0;

int isSmartSchEnabled() {
    return smart_sch_enabled;
}
void setSmartSchEnabled(int s) {
    smart_sch_enabled = s;
}


inline ncclDataType_t getNcclDataType(at::ScalarType t) {
    switch (t) {
        case at::kChar: return ncclInt8;
        case at::kByte: return ncclUint8;
        case at::kFloat: return ncclFloat;
        case at::kDouble: return ncclDouble;
        case at::kInt: return ncclInt32;
        case at::kLong: return ncclInt64;
        case at::kHalf: return ncclHalf;
        case at::kBool: return ncclUint8;
#if defined(ENABLE_NCCL_BF16_DATATYPE)
        case at::kBFloat16: return ncclBfloat16;
#endif
        default: return ncclChar;
    }
}


// 将 t 中的梯度数据收集到 root 目标进程中
void _reduce_grad(
        torch::Tensor t,
        long root,
        long expert_size,
        std::vector<bool> shadow_experts) {
    auto smgr = getCudaStreamManager(t.device().index());
    cudaEvent_t evt_stash;
    cudaEventCreate(&evt_stash);
    cudaEventRecord(evt_stash, smgr->torchStream());
    FMOE_SWE(smgr->stream(0), evt_stash);
    cudaEventDestroy(evt_stash); 
    int rank;
    NCCL_SAFE_CALL(ncclCommUserRank(smgr->ncclcomm, &rank));
    auto buf = t.new_zeros({expert_size});
    if (!shadow_experts[rank]) {
        t = buf;
    }
    auto dtype = getNcclDataType(t.scalar_type());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
            t.scalar_type(), "fmoe_cuda_reduce_grad", ([&] {
            void* buf = (void*)t.data_ptr<scalar_t>();
            NCCL_SAFE_CALL(ncclReduce(buf, buf, expert_size,
                        dtype,
                        ncclSum, root,
                        smgr->ncclcomm, smgr->stream(0)));
        })
    );
}

void _all_reduce_grad(
    torch::Tensor t,
    long root,
    long expert_size,
    std::vector <bool> shadow_experts) {
    
    // 获取 CUDA 流管理器
    auto smgr = getCudaStreamManager(t.device().index());

    // 创建和记录 CUDA 事件
    cudaEvent_t evt_stash;
    cudaEventCreate(&evt_stash);
    cudaEventRecord(evt_stash, smgr->torchStream());
    FMOE_SWE(smgr->stream(0), evt_stash);
    cudaEventDestroy(evt_stash);

    // 获取 NCCL 数据类型
    auto dtype = getNcclDataType(t.scalar_type());

    // 使用 AT_DISPATCH_FLOATING_TYPES_AND2 宏来处理不同的数据类型
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
            t.scalar_type(), "fmoe_cuda_reduce_grad", ([&] {
            void* buf = (void*)t.data_ptr<scalar_t>();
            int rank;
            NCCL_SAFE_CALL(ncclCommUserRank(smgr->ncclcomm, &rank));
            // 在 root 进程中创建一个新的全0缓冲区
            void* sum_buf = nullptr;
            if (rank == root) {
                sum_buf = malloc(expert_size * sizeof(scalar_t));
                cudaMemset(sum_buf, 0, expert_size * sizeof(scalar_t));
            }

            // 使用 ncclReduce 进行梯度求和
            // NCCL_SAFE_CALL(ncclReduce(buf, buf, expert_size,
            //             dtype,
            //             ncclSum, root,
            //             smgr->ncclcomm, smgr->stream(0)));

            // 同步流，确保 ncclReduce 完成
            cudaStreamSynchronize(smgr->stream(0));

            // 在 expert_replicas 中进行结果同步
            
            // NCCL_SAFE_CALL(ncclGroupStart());
            // if (rank == root) {
            //     for(int  rep = 0; rep < shadow_experts.size();++rep){
            //         if(rep == rank || !shadow_experts[rep]) continue;
            //         NCCL_SAFE_CALL(ncclRecv(buf, expert_size,
            //                                         dtype, rep,
            //                                         smgr->ncclcomm, smgr->stream(0)));
            //         // 将收到的内容加到 sum_buf 上
            //         // for(int i = 0;i < expert_size ;i++)  sum_buf[i] += buf[i];
            //         atomicAdd((scalar_t*)sum_buf, (scalar_t*)buf, expert_size);

            //     }
            //     // 将 sum_buf 中的内容复制回 buf
            //     cudaMemcpy(buf, sum_buf, expert_size * sizeof(scalar_t), cudaMemcpyDeviceToDevice);
            // } 
            // else {
            //     NCCL_SAFE_CALL(ncclSend(buf, expert_size,
            //                 dtype, root,
            //                 smgr->ncclcomm, smgr->stream(0)));
            // }
            // NCCL_SAFE_CALL(ncclGroupEnd());
            // // 同步流，确保所有通信完成
            // cudaStreamSynchronize(smgr->stream(0));

            // // 在 root 进程中释放 sum_buf
            // if (rank == root) {
            //     free(sum_buf);
            // }
        }));
}
std::vector<torch::Tensor> _smart_sch_forward(
        torch::Tensor input_buf,
        torch::Tensor local_expert_count,
        torch::Tensor global_expert_count,
        std::vector<std::vector<bool>> stored_models,
        std::vector<bool> expert_select,
        long global_batch_size,
        long expert_size,
        long n_workers,
        long num_replicas,
        py::function forward_fn,
        py::function get_param_fn,
        py::function stash_fn,
        py::function pop_fn,
        long if_stored) { 
    if (pipeline_gran == -1) {
        char* p = getenv("FMOE_FASTER_GROUP_SIZE");
        if (p) {
            pipeline_gran = atoi(p);
        } else {
            pipeline_gran = 4;
        }
        setSmartSchEnabled(1);
    }

    auto smgr = getCudaStreamManager(input_buf.device().index());
    int rank;
    NCCL_SAFE_CALL(ncclCommUserRank(smgr->ncclcomm, &rank));

    const auto num_expert = local_expert_count.size(0) / n_workers;
    const auto d_model = input_buf.size(1);

    // 创建全局输入和输出缓冲区，以及本地输出缓冲区
    auto global_input_buf = input_buf.new_zeros({global_batch_size, d_model});
    auto global_output_buf = input_buf.new_zeros({global_batch_size, d_model});
    auto output_buf = input_buf.new_zeros({input_buf.size(0), d_model});

    // get chosen expert params
    std::vector<torch::Tensor> params;
    for (long i = 0; i < num_expert * n_workers; ++i) {
        if (expert_select[i]) {
            torch::Tensor t = input_buf.new_empty({expert_size});
            if (i / num_expert == rank) {
                get_param_fn(t, i % num_expert);
            }
            params.push_back(t);
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
            input_buf.scalar_type(), "fmoe_cuda_smart_sch_forward", ([&] {
        fmoe_cuda_fused_forward_impl( // forward！！！
            forward_fn,
            stash_fn,
            pop_fn,
            input_buf.device(),
            params,

            input_buf.data_ptr<scalar_t>(),
            global_input_buf.data_ptr<scalar_t>(),
            global_output_buf.data_ptr<scalar_t>(),
            output_buf.data_ptr<scalar_t>(),

            local_expert_count.data_ptr<long>(),
            global_expert_count.data_ptr<long>(),
            stored_models, // 二维布尔数组
            d_model, num_expert, num_replicas, rank, n_workers, expert_size,
            if_stored,expert_select,
            pipeline_gran, smgr); 
    }));

    return {output_buf, global_input_buf};
}

torch::Tensor _smart_sch_backward(
        torch::Tensor grad_out,
        torch::Tensor local_expert_count,
        torch::Tensor global_expert_count,
        std::vector<std::vector<bool>> stored_models,
        std::vector<bool> expert_select,
        long buf_batch_size,
        long global_batch_size,
        long n_workers,
        py::function backward_fn,
        py::function stash_fn,
        py::function pop_fn,
        py::function collect_fn,
        py::function set_grad_fn) {
    const auto num_expert = local_expert_count.size(0) / n_workers;
    auto smgr = getCudaStreamManager(grad_out.device().index());
    int rank;
    ncclCommUserRank(smgr->ncclcomm, &rank);
    const auto d_model = grad_out.size(1);
    auto global_grad_out = grad_out.new_zeros({global_batch_size, d_model});
    auto global_grad_in = grad_out.new_zeros({global_batch_size, d_model});
    auto grad_in = grad_out.new_zeros({buf_batch_size, d_model});
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(grad_out.scalar_type(),
            "fmoe_cuda_smartsch_backward", ([&] {
        fmoe_cuda_fused_backward_impl(
            backward_fn,
            stash_fn,
            pop_fn,
            collect_fn,
            set_grad_fn,
            grad_out.device(),

            grad_out.data_ptr<scalar_t>(),
            global_grad_out.data_ptr<scalar_t>(),
            global_grad_in.data_ptr<scalar_t>(),
            grad_in.data_ptr<scalar_t>(),

            local_expert_count.data_ptr<long>(),
            global_expert_count.data_ptr<long>(),
            stored_models,
            expert_select,
            d_model, num_expert, rank, n_workers,
            pipeline_gran, smgr);
    }));
    return grad_in;
}
#endif

