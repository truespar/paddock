// lanes.cuh - two walks side by side on one device, a prompt's and a decode
// round's: what a launch of one leaves the other (slot 1211).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Streams share the SMs block by block, the one of the higher priority first in
// line, and a block that fills an SM has it until it ends. So a launch whose
// blocks stay until all its work is done keeps the other stream's off the
// device, whatever their priorities. Two things leave them room:
//
//   turns    A block takes `stay` tasks and ends, and whoever is first in line
//            has its SM. For the launches that the SMs' products pace: a
//            prompt's.
//   a share  The launch has `sms` blocks, fewer than there are SMs. For those
//            that the memory paces, a decode walk's planes and experts: on
//            GB10 half the SMs bring four fifths of the bytes that all of them
//            do (160 GB/s over 24 blocks, 198 over 48, planes of NVFP4 at
//            eight rows, alone), and the other half multiplies for the prompt
//            meanwhile.
//
// Both belong to the stream (slot 1211), so that a launch is the same call
// wherever it runs. A stream of which nothing is said has the device to itself.

#include <atomic>
#include <mutex>

// How many tasks a block takes before it leaves its SM to whoever is first in
// line: `stay`, or (0) as many as there are. The blocks of a launch begin
// together; its first ones, one an SM, leave after a part of it each, so that
// from then on an SM is free every stay / SMs of a task's time and not all of
// them at once.
__host__ __device__ __forceinline__ uint32_t pd_lane_quota(uint32_t block, uint32_t stay,
                                                           uint32_t sms) {
    return stay == 0u ? ~0u : block < sms ? (stay * (block + 1u) + sms - 1u) / sms : stay;
}
// The blocks of a launch over at most `tasks` tasks
static uint32_t pd_lane_grid(uint32_t tasks, uint32_t stay, uint32_t sms) {
    if (stay == 0u) return sms;
    uint32_t n = 0u;
    for (uint32_t done = 0u; done < tasks && n < sms; ++n) done += pd_lane_quota(n, stay, sms);
    uint32_t first = 0u;
    for (uint32_t i = 0; i < n; ++i) first += pd_lane_quota(i, stay, sms);
    return n + (tasks > first ? (tasks - first + stay - 1u) / stay : 0u);
}

// What is said of a stream: written before its launches, by the thread that
// makes them, one writer at a time (two models may load on two threads); the
// launches read it without a lock
struct PdLane {
    std::atomic<const void*> stream;
    uint32_t sms, stay;
};
static PdLane pd_lanes[16];
static const PdLane* pd_lane_of(const void* stream) {
    for (const PdLane& l : pd_lanes)
        if (stream != nullptr && l.stream.load(std::memory_order_acquire) == stream) return &l;
    return nullptr;
}
// The blocks on `stream` of a launch the memory paces: `blocks`, or the
// stream's share of the SMs, but `least` at the least
static uint32_t pd_lane_blocks(const void* stream, uint32_t blocks, uint32_t least = 1u) {
    const PdLane* const l = pd_lane_of(stream);
    return l == nullptr || l->sms == 0u ? blocks : max(least, min(blocks, l->sms));
}
// The tasks after which a block on `stream` ends, 0: none
static uint32_t pd_lane_stay(const void* stream) {
    const PdLane* const l = pd_lane_of(stream);
    return l == nullptr ? 0u : l->stay;
}

// 1211: what the launches on `stream` leave to other streams' from here on:
// those the memory paces (a decode walk's dense planes, its experts, the output
// head's screen) have `sms` blocks, and the blocks of those the products pace
// (a prompt walk's long ones) end after `stay` tasks. 0 and 0: the stream has
// the device to itself, as one does of which nothing was said. A captured launch
// keeps what held at its capture. No value depends on either. -1: too many
// streams (16).
PD_EXPORT int pd_lane_share(const void* stream, uint32_t sms, uint32_t stay) {
    static std::mutex writers;
    const std::lock_guard<std::mutex> one(writers);
    PdLane* at = nullptr;
    for (PdLane& l : pd_lanes) {
        const void* const s = l.stream.load(std::memory_order_relaxed);
        if (s == stream) {
            at = &l;
            break;
        }
        if (s == nullptr && at == nullptr) at = &l;
    }
    if (stream == nullptr || (sms | stay) == 0u) {
        if (stream != nullptr && at != nullptr &&
            at->stream.load(std::memory_order_relaxed) == stream)
            at->stream.store(nullptr, std::memory_order_release);
        return 0;
    }
    if (at == nullptr) return -1;
    at->sms = sms, at->stay = stay;
    at->stream.store(stream, std::memory_order_release);
    return 0;
}
