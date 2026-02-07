#include <unordered_map>
#include <mutex>
#include <cassert>
#include <thread>
#include <iostream>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include "fastermoe/status.h"
#include "stream_manager.h"

#define SMGR_N_STREAMS 16


cudaStream_t CudaStreamManager::stream(size_t idx) {
    if (this->use_default) {
        return c10::cuda::getCurrentCUDAStream().stream();
    }
    return this->streams[idx % SMGR_N_STREAMS];
}

cudaStream_t CudaStreamManager::torchStream() {
    return c10::cuda::getCurrentCUDAStream().stream();
}

cublasHandle_t CudaStreamManager::handle(size_t idx) {
    if (this->use_default) {
        return at::cuda::getCurrentCUDABlasHandle();
    }
    return this->handles[idx % SMGR_N_STREAMS];
}


void CudaStreamManager::syncTorch() {
    cudaStreamSynchronize(this->torchStream());
}

void CudaStreamManager::sync(int idx) {
    if (this->use_default) {
        return;
    }
    for (int i = 0; i < idx && i < SMGR_N_STREAMS; ++i) {
        cudaStreamSynchronize(streams[i]);
    }
}

void CudaStreamManager::setup(const int device) {
#ifdef FMOE_USE_NCCL
    this->ncclgood = 0;
    // Initialize nccl_good array to 0 (not initialized) for all expert communicators
    for (int i = 0; i < Number_expert; ++i) {
        this->nccl_good[i] = 0;
        this->nccl_comm[i] = NULL;
    }
#endif
    this->device = device;
    checkCudaErrors(cudaSetDevice(device));
    // 确保在重新设置前清理旧资源
    // 分别检查每个指针，避免在跨机训练时出现无效指针问题
    if (streams != nullptr) {
        for (size_t i = 0; i < SMGR_N_STREAMS; ++i) {
            checkCudaErrors(cudaStreamDestroy(streams[i]));
        }
        delete[] streams;
        streams = nullptr;
    }
    if (handles != nullptr) {
        for (size_t i = 0; i < SMGR_N_STREAMS; ++i) {
            checkCudaErrors(cublasDestroy(handles[i]));
        }
        delete[] handles;
        handles = nullptr;
    }
    streams = new cudaStream_t[SMGR_N_STREAMS];
    handles = new cublasHandle_t[SMGR_N_STREAMS];
    for (size_t i = 0; i < SMGR_N_STREAMS; ++i) {
        // SHOULD NOT USE: cudaStreamCreate(...)
        // more details in
        // https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html
        checkCudaErrors(cudaStreamCreateWithFlags(streams + i,
                        cudaStreamNonBlocking));
        checkCudaErrors(cublasCreate(handles + i));
        cublasSetStream(handles[i], streams[i]);
    }
}

void CudaStreamManager::destroy() {
    // 防止双重释放：检查指针是否已经被释放
    if (streams == nullptr && handles == nullptr) {
        return;
    }
    
    if (streams != nullptr) {
        for (size_t i = 0; i < SMGR_N_STREAMS; ++i) {
            checkCudaErrors(cudaStreamDestroy(streams[i]));
        }
        delete[] streams;
        streams = nullptr;
    }
    
    if (handles != nullptr) {
        for (size_t i = 0; i < SMGR_N_STREAMS; ++i) {
            checkCudaErrors(cublasDestroy(handles[i]));
        }
        delete[] handles;
        handles = nullptr;
    }
}

std::unordered_map<int, CudaStreamManager*> smgrs;
std::mutex smgr_mtx;

CudaStreamManager* getCudaStreamManager(const int device) {
    auto it = smgrs.find(device);
    if (it == smgrs.end()) {
        smgr_mtx.lock();
        it = smgrs.find(device);
        if (it == smgrs.end()) {
            auto smgr = new CudaStreamManager(device);
            smgrs.insert(std::pair<int, CudaStreamManager*>(device, smgr));
            smgr_mtx.unlock();
            return smgr;
        } else {
            smgr_mtx.unlock();
        }
    }
    return it->second;
}

