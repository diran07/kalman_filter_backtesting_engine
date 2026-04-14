/**
 * @file MarketDataHandler.hpp
 * @brief Simulates a UDP/TCP market-data tick stream from CSV or mock data.
 *
 * In production this class would wrap a raw socket (SOCK_DGRAM for UDP multicast
 * or SOCK_STREAM for TCP).  Here it simulates the same latency-sensitive
 * code paths by:
 *   1. Reading ticks from a CSV file (or a built-in synthetic generator).
 *   2. Parsing each line with zero-copy std::string_view slicing.
 *   3. Pushing parsed Tick structs into a LockFreeCircularBuffer<Tick>.
 *
 * Zero-Copy Philosophy:
 *   The raw line buffer is a fixed char[256] on the stack.  std::string_view
 *   fields point into that buffer — no heap allocation, no memcpy.  The Tick
 *   struct stores only POD doubles, so copying it into the circular buffer
 *   is a single cache-line write.
 *
 * Time Complexity : O(L) per tick where L = CSV line length (≈ constant)
 * Space Complexity: O(1) — uses the caller's circular buffer; no internal queue
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#pragma once

#include "LockFreeCircularBuffer.hpp"

#include <string>
#include <fstream>
#include <cstdint>
#include <string_view>

namespace qts {

/**
 * @struct Tick
 * @brief  Minimal market-data tick: two asset prices + timestamp.
 *
 * Sized to fit in 32 bytes (< 1 cache line) for efficient bulk transfer.
 */
struct Tick {
    double   price_x;       ///< Price of asset X (e.g. SPY)
    double   price_y;       ///< Price of asset Y (e.g. IVV)
    int64_t  timestamp_ns;  ///< Nanoseconds since epoch (or sequence number)
    bool     valid;         ///< False on parse error or EOF sentinel
};
static_assert(sizeof(Tick) <= 32, "Tick must fit in one cache line sub-block.");

/**
 * @class MarketDataHandler
 * @brief Produces Tick objects from a CSV source into a shared circular buffer.
 *
 * Expected CSV format (no header, comma-separated):
 *   <timestamp_ns>,<price_x>,<price_y>
 *
 * If no CSV path is provided the handler switches to a synthetic Brownian-motion
 * generator — useful for benchmarking without market data files.
 */
class MarketDataHandler {
public:
    using Buffer = LockFreeCircularBuffer<Tick, 4096>;

    /**
     * @brief Construct a handler attached to a shared circular buffer.
     * @param buffer   Reference to the SPSC queue shared with StrategyEngine.
     * @param csv_path Path to the tick CSV.  Empty string → synthetic mode.
     * @param seed     RNG seed for synthetic mode (default: 42).
     */
    explicit MarketDataHandler(Buffer&            buffer,
                               std::string        csv_path = "",
                               uint64_t           seed     = 42) noexcept;

    /**
     * @brief Emit up to max_ticks ticks into the buffer.
     *
     * Call this from the producer thread.  Returns the number of ticks
     * successfully pushed (may be < max_ticks if buffer is full).
     *
     * @param max_ticks  Maximum number of ticks to push in this call.
     * @return           Number of ticks pushed.  0 if source exhausted.
     */
    std::size_t emit(std::size_t max_ticks = 256) noexcept;

    /// Returns true if the data source has more ticks available.
    [[nodiscard]] bool hasMore() const noexcept { return has_more_; }

    /// Total ticks emitted since construction.
    [[nodiscard]] std::size_t totalEmitted() const noexcept { return total_emitted_; }

private:
    Buffer&     buffer_;
    std::string csv_path_;
    std::ifstream file_;
    bool         synthetic_;
    bool         has_more_ = true;
    std::size_t  total_emitted_ = 0;
    int64_t      seq_ = 0;

    // Synthetic mode state
    double       synth_x_ = 100.0;
    double       synth_y_ = 100.0;
    uint64_t     rng_state_;      ///< xorshift64 state (no-alloc PRNG)

    /// Fast xorshift64 PRNG  — no stdlib call, deterministic
    double nextGaussian() noexcept;
    uint64_t xorshift64() noexcept;

    /// Parse a single CSV line using string_view (zero-copy)
    /// Returns an invalid Tick on malformed input.
    static Tick parseLine(std::string_view line, int64_t seq) noexcept;
};

} // namespace qts
