/**
 * @file LockFreeCircularBuffer.hpp
 * @brief Single-Producer / Single-Consumer (SPSC) lock-free circular buffer.
 *
 * Design Goals:
 *   - Zero mutex / spinlock contention in the hot path
 *   - Cache-line separated head and tail to eliminate false sharing
 *   - Sequentially consistent loads/stores via std::atomic with carefully
 *     chosen memory orderings (acquire/release) to avoid unnecessary fences
 *   - Power-of-two capacity for index masking (bitwise AND instead of modulo)
 *
 * Memory Model:
 *   Producer writes:  tail_.store(new_tail, release)
 *   Consumer reads:   tail_.load(acquire)  ← observes all prior writes
 *
 * Jitter Minimisation:
 *   No system calls, no heap allocation after construction, predictable
 *   branch patterns (the compiler can emit a single cmov).
 *
 * Time Complexity : O(1) push and pop
 * Space Complexity: O(N) where N = capacity (must be power of 2)
 *
 * @tparam T   Element type.  Must be trivially copyable for safe lock-free use.
 * @tparam CAP Buffer capacity (must be a power of 2, default 4096).
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#pragma once

#include <atomic>
#include <array>
#include <cstddef>
#include <optional>
#include <type_traits>

namespace qts {

template <typename T, std::size_t CAP = 4096>
class LockFreeCircularBuffer {
    static_assert(std::is_trivially_copyable_v<T>,
        "LockFreeCircularBuffer requires a trivially copyable element type.");
    static_assert((CAP & (CAP - 1)) == 0,
        "LockFreeCircularBuffer capacity must be a power of two.");

public:
    LockFreeCircularBuffer() noexcept : head_(0), tail_(0) {}

    // Non-copyable, non-movable — atomics cannot be moved safely
    LockFreeCircularBuffer(const LockFreeCircularBuffer&)            = delete;
    LockFreeCircularBuffer& operator=(const LockFreeCircularBuffer&) = delete;

    /**
     * @brief Push one item (Producer thread only).
     *
     * Uses relaxed load of head_ (producer already owns head) and a
     * release store of tail_ to publish the new element to the consumer.
     *
     * @return true on success, false if the buffer is full.
     */
    [[nodiscard]] bool push(const T& item) noexcept {
        const std::size_t current_tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next_tail    = (current_tail + 1) & MASK;

        if (next_tail == head_.load(std::memory_order_acquire))
            return false;  // full

        buffer_[current_tail] = item;
        tail_.store(next_tail, std::memory_order_release);
        return true;
    }

    /**
     * @brief Pop one item (Consumer thread only).
     *
     * Acquire load of tail_ ensures all writes by the producer are visible.
     * Release store of head_ signals the producer that the slot is free.
     *
     * @return std::optional<T> — empty if the buffer is empty.
     */
    [[nodiscard]] std::optional<T> pop() noexcept {
        const std::size_t current_head = head_.load(std::memory_order_relaxed);

        if (current_head == tail_.load(std::memory_order_acquire))
            return std::nullopt;  // empty

        T item = buffer_[current_head];
        head_.store((current_head + 1) & MASK, std::memory_order_release);
        return item;
    }

    /// Non-blocking check; result may be stale by the time it is used.
    [[nodiscard]] bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) ==
               tail_.load(std::memory_order_acquire);
    }

    /// Returns the number of elements currently in the buffer (approximate).
    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return (t - h + CAP) & MASK;
    }

    static constexpr std::size_t capacity() noexcept { return CAP; }

private:
    static constexpr std::size_t MASK = CAP - 1;

    // -----------------------------------------------------------------------
    // Cache-line padding: head_ and tail_ are on separate cache lines (64 B)
    // to prevent false sharing between the producer and consumer threads.
    // -----------------------------------------------------------------------
    alignas(64) std::atomic<std::size_t> head_;
    alignas(64) std::atomic<std::size_t> tail_;
    alignas(64) std::array<T, CAP>       buffer_;
};

} // namespace qts
