#include "global_exchange.h"
#include "utils/fmoe_utils.h"
#include <torch/extension.h>

#ifdef FMOE_USE_NCCL
#include <nccl.h>


void fmoe_cuda_expert_exchange_impl(
        const long* local_expert_count,
        long* global_expert_count,
        int n_expert, int world_size,
        CudaStreamManager* smgr) {
    NCCL_SAFE_CALL(ncclGroupStart());
    for (int i = 0; i < world_size; ++i) {
        NCCL_SAFE_CALL(ncclSend(
                local_expert_count + n_expert * i,
                n_expert,
                ncclInt64,
                i,
                smgr->ncclcomm,
                smgr->torchStream()));
        NCCL_SAFE_CALL(ncclRecv(
                global_expert_count + n_expert * i,
                n_expert,
                ncclInt64,
                i,
                smgr->ncclcomm,
                smgr->torchStream()));
    }
    NCCL_SAFE_CALL(ncclGroupEnd());
}

torch::Tensor _expert_exchange(
        torch::Tensor local_expert_count,
        long n_expert, long n_workers) {
    auto global_expert_count = torch::empty_like(local_expert_count);
    auto smgr = getCudaStreamManager(local_expert_count.device().index());

    fmoe_cuda_expert_exchange_impl(
            local_expert_count.data_ptr<long>(),
            global_expert_count.data_ptr<long>(),
            n_expert, n_workers,
            smgr);
    return global_expert_count;
}

torch::Tensor _global_scatter(
        torch::Tensor input_buf,
        torch::Tensor local_expert_count,
        torch::Tensor global_expert_count,
        long batch_size, long n_workers) {
    CHECK_INPUT(input_buf);
    
    // CRITICAL FIX: 确保local_expert_count和global_expert_count在CUDA设备上
    // 如果它们在CPU上，将它们移到与input_buf相同的CUDA设备
    auto target_device = input_buf.device();
    TORCH_CHECK(target_device.is_cuda(), "input_buf must be on CUDA device");
    
    // 强制移动到CUDA设备并确保连续
    if (!local_expert_count.device().is_cuda() || local_expert_count.device() != target_device) {
        local_expert_count = local_expert_count.to(target_device).contiguous();
    } else if (!local_expert_count.is_contiguous()) {
        local_expert_count = local_expert_count.contiguous();
    }
    
    if (!global_expert_count.device().is_cuda() || global_expert_count.device() != target_device) {
        global_expert_count = global_expert_count.to(target_device).contiguous();
    } else if (!global_expert_count.is_contiguous()) {
        global_expert_count = global_expert_count.contiguous();
    }
    
    // 再次验证设备（防御性编程）
    TORCH_CHECK(local_expert_count.device().is_cuda() && local_expert_count.device() == target_device,
                "local_expert_count must be on CUDA device ", target_device);
    TORCH_CHECK(global_expert_count.device().is_cuda() && global_expert_count.device() == target_device,
                "global_expert_count must be on CUDA device ", target_device);

    auto n_expert = local_expert_count.size(0) / n_workers;
    auto in_feat = input_buf.size(1);
    auto global_input_buf = input_buf.new_empty({batch_size, in_feat});
    auto smgr = getCudaStreamManager(input_buf.device().index());

    // CRITICAL FIX: 在将count复制到CPU之前，必须同步CUDA流
    // 确保CUDA版本已经完成所有写入操作，否则CPU版本可能读取到旧值
    // 这会导致NCCL通信大小计算错误，进而导致死锁
    cudaStreamSynchronize(smgr->torchStream());
    
    // CRITICAL FIX: fmoe_cuda_global_scatter_impl在CPU代码中访问count指针
    // 需要将count复制到CPU，然后传递CPU指针
    // 但NCCL调用需要CUDA指针，所以我们需要同时保留CUDA和CPU版本
    auto local_expert_count_cpu = local_expert_count.cpu().contiguous();
    auto global_expert_count_cpu = global_expert_count.cpu().contiguous();
    
    // 确保CUDA版本也是连续的（用于NCCL）
    if (!local_expert_count.is_contiguous()) {
        local_expert_count = local_expert_count.contiguous();
    }
    if (!global_expert_count.is_contiguous()) {
        global_expert_count = global_expert_count.contiguous();
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
            input_buf.scalar_type(), "fmoe_cuda_global_scatter", ([&] {
        fmoe_cuda_global_scatter_impl<scalar_t>(
            input_buf.data_ptr<scalar_t>(),
            local_expert_count_cpu.data_ptr<long>(),
            global_expert_count_cpu.data_ptr<long>(),
            global_input_buf.data_ptr<scalar_t>(),
            in_feat, n_expert, n_workers,
            smgr
        );
    }));
    return global_input_buf;
}

torch::Tensor _global_gather(
        torch::Tensor output_buf,
        torch::Tensor local_expert_count,
        torch::Tensor global_expert_count,
        long batch_size, long n_workers) {
    CHECK_INPUT(output_buf);
    
    // CRITICAL FIX: 确保local_expert_count和global_expert_count在CUDA设备上
    // 如果它们在CPU上，将它们移到与output_buf相同的CUDA设备
    auto target_device = output_buf.device();
    TORCH_CHECK(target_device.is_cuda(), "output_buf must be on CUDA device");
    
    // 强制移动到CUDA设备并确保连续
    if (!local_expert_count.device().is_cuda() || local_expert_count.device() != target_device) {
        local_expert_count = local_expert_count.to(target_device).contiguous();
    } else if (!local_expert_count.is_contiguous()) {
        local_expert_count = local_expert_count.contiguous();
    }
    
    if (!global_expert_count.device().is_cuda() || global_expert_count.device() != target_device) {
        global_expert_count = global_expert_count.to(target_device).contiguous();
    } else if (!global_expert_count.is_contiguous()) {
        global_expert_count = global_expert_count.contiguous();
    }
    
    // 再次验证设备（防御性编程）
    TORCH_CHECK(local_expert_count.device().is_cuda() && local_expert_count.device() == target_device,
                "local_expert_count must be on CUDA device ", target_device);
    TORCH_CHECK(global_expert_count.device().is_cuda() && global_expert_count.device() == target_device,
                "global_expert_count must be on CUDA device ", target_device);

    auto n_expert = local_expert_count.size(0) / n_workers;
    auto out_feat = output_buf.size(1);
    auto local_output_buf = output_buf.new_empty({batch_size, out_feat});
    auto smgr = getCudaStreamManager(output_buf.device().index());

    // CRITICAL FIX: 在将count复制到CPU之前，必须同步CUDA流
    // 确保CUDA版本已经完成所有写入操作，否则CPU版本可能读取到旧值
    // 这会导致NCCL通信大小计算错误，进而导致死锁
    cudaStreamSynchronize(smgr->torchStream());
    
    // CRITICAL FIX: fmoe_cuda_global_gather_impl在CPU代码中访问count指针
    // 需要将count复制到CPU，然后传递CPU指针
    auto local_expert_count_cpu = local_expert_count.cpu().contiguous();
    auto global_expert_count_cpu = global_expert_count.cpu().contiguous();
    
    // 确保CUDA版本也是连续的（用于NCCL，虽然实际上NCCL只需要值）
    if (!local_expert_count.is_contiguous()) {
        local_expert_count = local_expert_count.contiguous();
    }
    if (!global_expert_count.is_contiguous()) {
        global_expert_count = global_expert_count.contiguous();
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
            output_buf.scalar_type(), "fmoe_cuda_global_gather", ([&] {
        fmoe_cuda_global_gather_impl<scalar_t>(
            output_buf.data_ptr<scalar_t>(),
            local_expert_count_cpu.data_ptr<long>(),
            global_expert_count_cpu.data_ptr<long>(),
            local_output_buf.data_ptr<scalar_t>(),
            out_feat, n_expert, n_workers,
            smgr
        );
    }));
    return local_output_buf;
}

#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 1 || \
        (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 13))
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#else
#include <c10d/ProcessGroupNCCL.hpp>
#endif

class HackNCCLGroup: public c10d::ProcessGroupNCCL {
public:
    ncclComm_t getcomm(at::Device dev) {
        ncclUniqueId ncclID;
        int rank = getRank();
        if (rank == 0) {
            ncclGetUniqueId(&ncclID);
        }
#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 1 || \
        (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 12))
        broadcastUniqueNCCLID(&ncclID,
                false,
                "fastmoe_nccl_comm",
                rank);
#elif defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 1 || \
        (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 8))
        broadcastUniqueNCCLID(&ncclID,
                c10d::OpType::SEND,
                "fastmoe_nccl_comm",
                rank);
#else
        broadcastUniqueNCCLID(&ncclID);
#endif
        ncclComm_t comm;
        NCCL_SAFE_CALL(ncclCommInitRank(&comm, getSize(), ncclID, rank));
        return comm;
    }
};

#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR >= 2)
void _ensure_nccl(c10d::ProcessGroup& p, torch::Tensor t) {
#else
void _ensure_nccl(c10d::ProcessGroupNCCL& p, torch::Tensor t) {
#endif  // TORCH_VERSION
    auto smgr = getCudaStreamManager(t.device().index());
    if (smgr->ncclgood) {
        return;
    }
#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR >= 2)
    HackNCCLGroup* h = (HackNCCLGroup*)(void*)
        (p.getBackend(c10d::ProcessGroup::NCCL).get());
#else
    HackNCCLGroup* h = (HackNCCLGroup*)(void*)&p;
#endif  // TORCH_VERSION
    smgr->ncclcomm = h->getcomm(t.device());
    if (smgr->ncclcomm != 0) {
        smgr->ncclgood = 1;
    } else {
        std::cerr << "Nccl initialization failed\n";
    }
}

class HackNCCLGroup1: public c10d::ProcessGroupNCCL {
public:
    ncclComm_t getcomm(at::Device dev,const std::vector<int>& ranks) {
        ncclUniqueId ncclID;
        int rank = getRank();
        if (rank == ranks[0]) {
            ncclGetUniqueId(&ncclID);
        }
        for(int i = 0 ; i < ranks.size() ; i++){
            if(rank != ranks[i]) continue;
            #if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 1 || \
                    (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 12))
                    broadcastUniqueNCCLID(&ncclID,
                            false,
                            "fastmoe_nccl_comm",
                            rank);
            #elif defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 1 || \
                    (TORCH_VERSION_MAJOR == 1 && TORCH_VERSION_MINOR >= 8))
                    broadcastUniqueNCCLID(&ncclID,
                            c10d::OpType::SEND,
                            "fastmoe_nccl_comm",
                            rank);
            #else
                    broadcastUniqueNCCLID(&ncclID);
            #endif 
        }

        ncclComm_t comm;
        NCCL_SAFE_CALL(ncclCommInitRank(&comm, ranks.size(), ncclID, std::distance(ranks.begin(),
                      std::find(ranks.begin(), ranks.end(), rank))));
        return comm;
    }

};

#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR >= 2)
void _ensure_nccl_1(c10d::ProcessGroup& p,const std::vector<int> ranks , int idx,torch::Tensor t,int node_rank) {
#else
void _ensure_nccl_1(c10d::ProcessGroupNCCL& p,const std::vector<int> ranks, int idx,torch::Tensor t,int node_rank) {
#endif  // TORCH_VERSION
    auto smgr = getCudaStreamManager(t.device().index());
    
    // Note: HackNCCLGroup1 is not directly used here, but kept for future use
    // if we need to implement custom NCCL operations similar to HackNCCLGroup
    
    // Calculate global rank: device_index + node_rank * GPUS_PER_NODE
    // Note: GPUS_PER_NODE is typically 4, but we calculate it dynamically
    int global_rank = t.device().index() + node_rank * 4;
    auto it = std::find(ranks.begin(), ranks.end(), global_rank);
    
    // CRITICAL: Ensure base communicator is initialized before split
    // If ncclcomm is not initialized, we cannot proceed
    if (!smgr->ncclgood) {
        std::cerr << "ERROR: ncclcomm not initialized before split! "
                  << "ensure_comm must be called first." << std::endl;
        smgr->nccl_good[idx] = 0;
        return;
    }
    
    // CRITICAL FIX: ncclCommSplit requires ALL processes to call it synchronously
    // Reference: premoe-rl uses ncclCommInitRank which doesn't have this requirement,
    // but fastmoe-RLopt uses ncclCommSplit which does.
    //
    // The fundamental issue: If some processes have the communicator and return early,
    // while others don't have it and call ncclCommSplit, we get deadlock.
    //
    // Solution: Remove the early return check. Instead, always call ncclCommSplit
    // if the communicator doesn't exist locally. The Python barriers ensure all
    // processes reach here with the same state (all should not have the communicator
    // on first call). If communicator already exists, we should not be here because
    // Python barriers ensure synchronization.
    
    // CRITICAL FIX: ncclCommSplit requires ALL processes to call it synchronously
    // Python layer now uses allreduce to synchronize the decision, so all processes
    // should have the same state when reaching here. But we still check to be safe.
    //
    // If communicator already exists, we can skip (Python allreduce ensures all processes agree).
    // If it doesn't exist, we create it (all processes will call ncclCommSplit together).
    bool comm_exists = (smgr->nccl_good[idx] && smgr->nccl_comm[idx] != NULL);
    
    if (comm_exists) {
        // Communicator exists. Python allreduce ensures all processes are synchronized,
        // so all processes should have the same state and can safely return.
        return;
    }
    
    // Communicator doesn't exist locally, create it
    // Processes not in ranks should use NCCL_SPLIT_NOCOLOR
    // For processes in ranks, use color=1; for others, use NCCL_SPLIT_NOCOLOR
    // The 'key' parameter is used to determine rank order within the same color
    int color = (it != ranks.end()) ? 1 : NCCL_SPLIT_NOCOLOR;
    int key = global_rank;  // Use global rank as key for rank ordering
    
    // Call ncclCommSplit - ALL processes must call this synchronously
    // Python barrier ensures all processes reach here together
    ncclResult_t result = ncclCommSplit(smgr->ncclcomm, color, key, &smgr->nccl_comm[idx], NULL);
    if (result != ncclSuccess) {
        std::cerr << "NCCL split failed (idx=" << idx << ", rank=" << global_rank 
                  << "): " << ncclGetErrorString(result) << std::endl;
        smgr->nccl_good[idx] = 0; // 明确标记失败
        return;
    }
    else{
        smgr->nccl_good[idx] = 1; // 明确标记成功
    }
    // if (smgr->nccl_comm[idx] != 0) {
    //     smgr->nccl_good[idx] = 1;
    // } else {
    //     std::cerr << "Nccl initialization failed\n";
    // }
}

#endif  // FMOE_USE_NCCL
