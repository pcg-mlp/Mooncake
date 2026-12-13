// Copyright 2024 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tent/runtime/platform.h"

#ifdef KLLM_USE_KUNLUN
#include <cuda_runtime_api.h>
#include <xpu/runtime.h>

#include "tent/platform/cpu.h"
#elif defined(USE_CUDA)
#include "tent/platform/cuda.h"
#elif defined(USE_HIP)
#include "tent/platform/rocm.h"
#elif defined(USE_SUNRISE)
#include "tent/platform/sunrise.h"
#elif defined(USE_ASCEND) || defined(USE_ASCEND_DIRECT)
#include "tent/platform/ascend.h"
#elif defined(USE_TPU)
#include "tent/platform/tpu.h"
#else
#include "tent/platform/cpu.h"
#endif

namespace mooncake {
namespace tent {

#ifdef KLLM_USE_KUNLUN
namespace {

class KunlunPlatform final : public CpuPlatform {
   public:
    KunlunPlatform(std::shared_ptr<Config> conf, int device)
        : CpuPlatform(std::move(conf)), device_(device) {}

    const std::string type() const override { return "kunlun"; }

    Status probe(std::vector<Topology::NicEntry>& nics,
                 std::vector<Topology::MemEntry>& memory) override {
        if (xpu_set_device(device_) != XPU_SUCCESS)
            return Status::InternalError("Unable to bind the Kunlun device");
        // The shim cannot classify even host pointers until the device
        // allocator has been initialized. TENT starts before KV allocation.
        void* ptr = nullptr;
        int rc = xpu_malloc(&ptr, 1, XPU_MEM_HBM);
        if (rc == XPU_SUCCESS) rc = xpu_free(ptr);
        if (rc != XPU_SUCCESS)
            return Status::InternalError("Kunlun allocator initialization failed: " +
                                         std::to_string(rc));
        return CpuPlatform::probe(nics, memory);
    }

    MemoryType getMemoryType(void* ptr) override {
        cudaPointerAttributes attrs{};
        return queryKunlunPointer(ptr, attrs);
    }

    const std::vector<RangeLocation> getLocation(
        void* ptr, size_t length, bool skip_prefault) override {
        cudaPointerAttributes attrs{};
        const auto type = queryKunlunPointer(ptr, attrs);
        if (type == MTYPE_CPU)
            return CpuPlatform::getLocation(ptr, length, skip_prefault);
        const auto location = type == MTYPE_KUNLUN
                                  ? "kunlun:" + std::to_string(attrs.device)
                                  : "unknown:0";
        return {{reinterpret_cast<uint64_t>(ptr), length, location}};
    }

    Status allocate(void** ptr, size_t length, MemoryOptions& options) override {
        if (LocationParser(options.location).type() == "kunlun")
            return Status::NotImplemented(
                "Kunlun device buffers must be allocated by the caller");
        return CpuPlatform::allocate(ptr, length, options);
    }

    Status copy(void* dst, void* src, size_t length) override {
        if (length == 0) return Status::OK();
        cudaPointerAttributes src_attrs{}, dst_attrs{};
        const auto src_type = queryKunlunPointer(src, src_attrs);
        const auto dst_type = queryKunlunPointer(dst, dst_attrs);
        if (src_type == MTYPE_UNKNOWN || dst_type == MTYPE_UNKNOWN)
            return Status::InvalidArgument("Unable to classify Kunlun copy buffer");
        if (src_type == MTYPE_CPU && dst_type == MTYPE_CPU)
            return CpuPlatform::copy(dst, src, length);

        const bool src_device = src_type == MTYPE_KUNLUN;
        const bool dst_device = dst_type == MTYPE_KUNLUN;
        auto kind = XPU_DEVICE_TO_DEVICE;
        if (!src_device) kind = XPU_HOST_TO_DEVICE;
        if (!dst_device) kind = XPU_DEVICE_TO_HOST;
        const int rc = xpu_memcpy(dst, src, length, kind);
        if (rc != XPU_SUCCESS)
            return Status::InternalError("Kunlun buffer copy failed: " +
                                         std::to_string(rc));
        return Status::OK();
    }

   private:
    // TCP's worker threads do not inherit the Ksana executor's current XPU.
    // Each executor process owns one logical device. The SDK exposes pointer
    // queries through its compatibility library, and copies use native XPU.
    MemoryType queryKunlunPointer(void* ptr, cudaPointerAttributes& attrs) {
        int current = -1;
        if (xpu_current_device(&current) != XPU_SUCCESS ||
            (current != device_ && xpu_set_device(device_) != XPU_SUCCESS))
            return MTYPE_UNKNOWN;
        if (cudaPointerGetAttributes(&attrs, ptr) != cudaSuccess) {
            // A new thread reports logical device 0 before it has bound
            // any device, so the numeric ID alone is not sufficient.
            if (xpu_set_device(device_) != XPU_SUCCESS ||
                cudaPointerGetAttributes(&attrs, ptr) != cudaSuccess)
                return MTYPE_UNKNOWN;
        }
        if (attrs.type == cudaMemoryTypeDevice)
            return attrs.device == device_ ? MTYPE_KUNLUN : MTYPE_UNKNOWN;
        if (attrs.type == cudaMemoryTypeHost ||
            attrs.type == cudaMemoryTypeUnregistered)
            return MTYPE_CPU;
        return MTYPE_UNKNOWN;
    }

    const int device_;
};
}  // namespace
#endif

Platform& Platform::getLoader(std::shared_ptr<Config> conf) {
    static std::shared_ptr<Platform> g_instance;
    static std::once_flag flag;
    std::call_once(flag, [&]() {
#ifdef KLLM_USE_KUNLUN
        const int device = conf ? conf->get("kunlun_device", -1) : -1;
        if (device >= 0)
            g_instance = std::make_shared<KunlunPlatform>(conf, device);
        else
            g_instance = std::make_shared<CpuPlatform>(conf);
#elif defined(USE_CUDA)
        g_instance = std::make_shared<CudaPlatform>(conf);
#elif defined(USE_HIP)
        g_instance = std::make_shared<RocmPlatform>(conf);
#elif defined(USE_SUNRISE)
        g_instance = std::make_shared<SunrisePlatform>(conf);
#elif defined(USE_ASCEND) || defined(USE_ASCEND_DIRECT)
        g_instance = std::make_shared<AscendPlatform>(conf);
#elif defined(USE_TPU)
        g_instance = std::make_shared<TpuPlatform>(conf);
#else
        g_instance = std::make_shared<CpuPlatform>(conf);
#endif
    });
    return *g_instance;
}
}  // namespace tent
}  // namespace mooncake
