/**
 * @file MarketDataHandler.cpp
 * @brief Implementation of MarketDataHandler: CSV and synthetic tick sources.
 *
 * Key latency decisions:
 *   - std::string_view slicing avoids any heap alloc during parsing (O(L))
 *   - xorshift64 PRNG avoids system entropy calls in synthetic mode
 *   - Box-Muller transform converts two uniform samples to Gaussian
 *
 * Time Complexity : O(L) per tick (L ≈ CSV line length, typically < 40 chars)
 * Space Complexity: O(1) — stack-only working buffers
 */

#include "MarketDataHandler.hpp"

#include <cmath>
#include <cstring>
#include <charconv>
#include <limits>

namespace qts {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

MarketDataHandler::MarketDataHandler(Buffer& buffer,
                                     std::string csv_path,
                                     uint64_t seed) noexcept
    : buffer_(buffer)
    , csv_path_(std::move(csv_path))
    , synthetic_(csv_path_.empty())
    , rng_state_(seed != 0 ? seed : 0xDEADBEEFCAFEBABEULL)
{
    if (!synthetic_) {
        file_.open(csv_path_);
        if (!file_.is_open()) {
            synthetic_ = true;   // fall back to synthetic on open failure
        }
    }
}

// ---------------------------------------------------------------------------
// Tick emission
// ---------------------------------------------------------------------------

std::size_t MarketDataHandler::emit(std::size_t max_ticks) noexcept {
    std::size_t pushed = 0;

    if (synthetic_) {
        // Correlated geometric Brownian motion:
        //   dX = 0.05*X*dt + 0.20*X*sqrt(dt)*Z1
        //   dY = 0.05*Y*dt + 0.20*Y*sqrt(dt)*(ρZ1 + sqrt(1−ρ²)Z2)
        // with ρ = 0.95 (highly correlated pair like SPY/IVV)
        constexpr double dt   = 1.0 / 252.0 / 390.0;  // 1 minute in trading-years
        constexpr double mu   = 0.05;
        constexpr double vol  = 0.20;
        constexpr double rho  = 0.95;
        constexpr double rho2 = std::sqrt(1.0 - rho * rho);  // compile-time

        for (std::size_t i = 0; i < max_ticks; ++i) {
            const double z1 = nextGaussian();
            const double z2 = nextGaussian();

            synth_x_ *= std::exp((mu - 0.5*vol*vol)*dt + vol*std::sqrt(dt)*z1);
            synth_y_ *= std::exp((mu - 0.5*vol*vol)*dt + vol*std::sqrt(dt)*(rho*z1 + rho2*z2));

            const Tick t{synth_x_, synth_y_, seq_++, true};
            if (!buffer_.push(t)) break;
            ++pushed;
        }
        if (seq_ >= 50000) has_more_ = false;  // end synthetic run

    } else {
        // CSV mode: read up to max_ticks lines
        char line_buf[256];
        for (std::size_t i = 0; i < max_ticks; ++i) {
            if (!file_.getline(line_buf, sizeof(line_buf))) {
                has_more_ = false;
                break;
            }
            const Tick t = parseLine(std::string_view{line_buf}, seq_++);
            if (!t.valid) continue;
            if (!buffer_.push(t)) break;
            ++pushed;
        }
    }

    total_emitted_ += pushed;
    return pushed;
}

// ---------------------------------------------------------------------------
// CSV parsing with std::string_view (zero-copy)
// ---------------------------------------------------------------------------

Tick MarketDataHandler::parseLine(std::string_view line, int64_t seq) noexcept {
    Tick t{0.0, 0.0, seq, false};

    // Field 0: timestamp_ns
    auto comma1 = line.find(',');
    if (comma1 == std::string_view::npos) return t;
    int64_t ts = 0;
    auto [p1, e1] = std::from_chars(line.data(), line.data() + comma1, ts);
    if (e1 != std::errc{}) return t;
    t.timestamp_ns = ts;

    // Field 1: price_x
    line.remove_prefix(comma1 + 1);
    auto comma2 = line.find(',');
    if (comma2 == std::string_view::npos) return t;
    // std::from_chars doesn't support float in all compilers; use manual parse
    // via a null-terminated copy of just the field (still stack-only).
    char tmp[32]{};
    auto len = std::min(comma2, sizeof(tmp) - 1);
    std::memcpy(tmp, line.data(), len);
    char* end{};
    t.price_x = std::strtod(tmp, &end);
    if (end == tmp) return t;

    // Field 2: price_y
    line.remove_prefix(comma2 + 1);
    len = std::min(line.size(), sizeof(tmp) - 1);
    std::memcpy(tmp, line.data(), len);
    tmp[len] = '\0';
    t.price_y = std::strtod(tmp, &end);
    if (end == tmp) return t;

    t.valid = true;
    return t;
}

// ---------------------------------------------------------------------------
// xorshift64 PRNG + Box-Muller Gaussian
// ---------------------------------------------------------------------------

uint64_t MarketDataHandler::xorshift64() noexcept {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 7;
    rng_state_ ^= rng_state_ << 17;
    return rng_state_;
}

double MarketDataHandler::nextGaussian() noexcept {
    // Box-Muller: uses two uniform(0,1) samples
    constexpr double scale = 1.0 / static_cast<double>(0xFFFFFFFFFFFFFFFFULL);
    const double u1 = static_cast<double>(xorshift64()) * scale + 1e-12;
    const double u2 = static_cast<double>(xorshift64()) * scale;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

} // namespace qts
