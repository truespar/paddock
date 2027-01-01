#pragma once
// Host-side launcher state, one copy a device.
//
// A launcher remembers things between calls: that it raised a kernel's shared
// memory limit, a scratch plane it allocated, the tensor maps it encoded. All
// of that belongs to ONE device. cudaFuncSetAttribute applies to the current
// device only, and a scratch pointer is another card's memory anywhere else.
// Two ranks of a tensor-parallel group run the same launchers from two threads
// on two devices, so a plain `static` would (a) skip the attribute on the
// second card, whose launch then fails, (b) hand one scratch plane to both
// ranks at once, and (c) race.
//
// So no launcher keeps a bare mutable static; it declares one of these, and
// `name` is then an ordinary T& (or array reference) to this device's copy:
//
//     PD_DEV_STATIC(bool, attr, false);
//     if (!attr) { cudaFuncSetAttribute(...); attr = true; }
//
// A source check holds the rule. Deliberately outside it:
// thread_local buffers, measurement overrides, and `static const` properties
// of the die - a group refuses to form over unlike dies.
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <mutex>

// Ordinals past the table share slot 0. Right for the one device such a
// process serves on; a group refuses an ordinal it cannot keep apart.
static constexpr int PD_MAX_DEV = 16;

static inline int pd_dev() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= PD_MAX_DEV) return 0;
    return d;
}

template <class T>
struct PdDevState {
    T v[PD_MAX_DEV];
    explicit PdDevState(T init) { for (T& x : v) x = init; }
};

template <class T>
struct PdDevOnce {
    T v[PD_MAX_DEV];
    std::once_flag f[PD_MAX_DEV];
    template <class F>
    T& get(F&& make) {
        const int d = pd_dev();
        std::call_once(f[d], [&] { v[d] = make(); });
        return v[d];
    }
};

#define PD_DEV_STATIC(T, name, init)                 \
    static PdDevState<T> name##_dev{(T)(init)};      \
    T& name = name##_dev.v[pd_dev()]
// zero-initialised, like the static array it stands for
#define PD_DEV_STATIC_ARR(T, name, n)                \
    static T name##_dev[PD_MAX_DEV][n];              \
    T(&name)[n] = name##_dev[pd_dev()]
// evaluated once a device, at first use there
#define PD_DEV_ONCE(T, name, ...)                    \
    static PdDevOnce<T> name##_dev;                  \
    T& name = name##_dev.get([&]() -> T { return __VA_ARGS__; })
