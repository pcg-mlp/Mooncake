#pragma once

#include <glog/logging.h>

#include <atomic>
#include <chrono>
#include <cstdint>

namespace mooncake {
namespace rpc_diag {

// master 侧 RPC handler 级取证：按名字记录执行耗时与在飞数量。
// 目的：区分「handler 排队（rpc_thread_num 不够）」和「回包路径慢」。
inline std::atomic<int64_t>& Inflight() {
    static std::atomic<int64_t> value{0};
    return value;
}
inline std::atomic<int64_t>& InflightMax() {
    static std::atomic<int64_t> value{0};
    return value;
}
inline std::atomic<int64_t>& SlowCount() {
    static std::atomic<int64_t> value{0};
    return value;
}

class RpcHandlerScope {
   public:
    explicit RpcHandlerScope(const char* name)
        : name_(name), start_(std::chrono::steady_clock::now()) {
        const int64_t current =
            Inflight().fetch_add(1, std::memory_order_relaxed) + 1;
        int64_t prev = InflightMax().load(std::memory_order_relaxed);
        while (current > prev &&
               !InflightMax().compare_exchange_weak(
                   prev, current, std::memory_order_relaxed)) {
        }
    }

    ~RpcHandlerScope() {
        const int64_t current =
            Inflight().fetch_sub(1, std::memory_order_relaxed) - 1;
        const auto exec_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_)
                .count();
        if (exec_ms > kSlowMs) {
            SlowCount().fetch_add(1, std::memory_order_relaxed);
            LOG(WARNING) << "[GC-DIAG] rpc handler slow: name=" << name_
                         << ", exec_ms=" << exec_ms
                         << ", inflight=" << current;
        }
    }

    RpcHandlerScope(const RpcHandlerScope&) = delete;
    RpcHandlerScope& operator=(const RpcHandlerScope&) = delete;

   private:
    static constexpr int64_t kSlowMs = 1000;
    const char* name_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace rpc_diag
}  // namespace mooncake
