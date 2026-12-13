#pragma once

#include "environ.h"
#include "rpc_client_io_context.h"

namespace mooncake {

inline uint32_t GetStoreRpcClientIoThreads() {
    return Environ::Get().GetStoreRpcClientIoThreads();
}

namespace detail {
struct StoreRpcClientIoContextPoolTag {};
// 心跳专用池：和数据面 RPC 不同的线程集合，数据面再忙也占不到心跳的 io 线程。
struct StoreHeartbeatIoContextPoolTag {};
}  // namespace detail

inline coro_io::io_context_pool& GetStoreRpcClientIoContextPool() {
    static auto& io_pool =
        GetRpcClientIoContextPool<detail::StoreRpcClientIoContextPoolTag>(
            GetStoreRpcClientIoThreads());
    return io_pool;
}

// 心跳线程数：心跳是 1 次/秒的小请求，2 个线程足够；
// 仍保留环境变量，便于出问题时单独调。
inline uint32_t GetStoreHeartbeatIoThreads() {
    const int configured =
        Environ::GetInt("MC_HEARTBEAT_RPC_CLIENT_IO_THREADS", 2);
    return configured > 0 ? static_cast<uint32_t>(configured) : 2u;
}

inline coro_io::io_context_pool& GetStoreHeartbeatIoContextPool() {
    static auto& io_pool =
        GetRpcClientIoContextPool<detail::StoreHeartbeatIoContextPoolTag>(
            GetStoreHeartbeatIoThreads());
    return io_pool;
}

}  // namespace mooncake
