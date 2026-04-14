/**
 * @file StrategyEngine.hpp
 * @brief Consumer thread: reads Ticks from the SPSC queue and runs the
 *        Kalman + OU pairs-trading strategy, recording PnL for export.
 *
 * Architecture:
 *   Producer thread → LockFreeCircularBuffer<Tick> → StrategyEngine
 *
 * The engine performs, per tick (all O(1)):
 *   1. Pop a Tick from the circular buffer.
 *   2. Pass (price_x, price_y) to KalmanFilter::update() → get residual + hedge ratio.
 *   3. Compute spread = price_y − β * price_x.
 *   4. Pass spread to OUProcess::update() → get z-score.
 *   5. Determine signal (long/short/flat).
 *   6. Mark-to-market open positions; record PnL.
 *
 * Execution Latency Budget (indicative):
 *   Kalman update   ≈  8 ns  (2×2 matrix ops, fits in L1 cache)
 *   OU update       ≈ 60 ns  (O(N) loop, N=60; usually in L2)
 *   Signal + PnL    ≈  2 ns
 *   Total           ≈ ~70 ns per tick (without system calls)
 *
 * Time Complexity : O(N) per tick (dominated by OU window regression)
 * Space Complexity: O(T) where T = number of ticks processed (PnL log)
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#pragma once

#include "KalmanFilter.hpp"
#include "OUProcess.hpp"
#include "LockFreeCircularBuffer.hpp"
#include "MarketDataHandler.hpp"

#include <vector>
#include <cstddef>

namespace qts {

/**
 * @struct TickRecord
 * @brief  Per-tick snapshot written to the results log.
 *         Used by the Python visualisation layer via PyBind11.
 */
struct TickRecord {
    int64_t timestamp_ns;
    double  price_x;
    double  price_y;
    double  hedge_ratio;
    double  spread;
    double  z_score;
    int     signal;       ///< +1 long spread, -1 short, 0 flat
    double  position_pnl; ///< Unrealised PnL of current position
    double  cum_pnl;      ///< Cumulative PnL
};

/**
 * @class StrategyEngine
 * @brief Consumer-side pairs-trading engine.
 */
class StrategyEngine {
public:
    using Buffer = LockFreeCircularBuffer<Tick, 4096>;

    /**
     * @brief Construct the engine.
     * @param buffer      Reference to the shared SPSC queue.
     * @param kf_delta    Kalman filter state diffusion constant.
     * @param ou_window   OU rolling window length (observations).
     * @param entry_z     Z-score entry threshold.
     * @param exit_z      Z-score exit threshold.
     * @param notional    Dollar notional per leg (e.g. 1e6).
     */
    explicit StrategyEngine(Buffer&     buffer,
                            double      kf_delta  = 1e-4,
                            std::size_t ou_window = 60,
                            double      entry_z   = 2.0,
                            double      exit_z    = 0.5,
                            double      notional  = 1e6) noexcept;

    /**
     * @brief Process up to max_ticks from the buffer.
     * @return Number of ticks actually processed.
     *
     * Time Complexity: O(max_ticks * N) where N = ou_window
     */
    std::size_t process(std::size_t max_ticks = 256) noexcept;

    /// Access the full tick-by-tick log (for Python export)
    [[nodiscard]] const std::vector<TickRecord>& log() const noexcept { return log_; }

    /// Final cumulative PnL
    [[nodiscard]] double finalPnL()     const noexcept;
    /// Maximum drawdown observed
    [[nodiscard]] double maxDrawdown()  const noexcept;
    /// Sharpe ratio (annualised, assuming 1-min bars)
    [[nodiscard]] double sharpeRatio()  const noexcept;

private:
    Buffer&      buffer_;
    KalmanFilter kf_;
    OUProcess    ou_;
    double       notional_;

    // Position state
    int          current_signal_ = 0;
    double       entry_spread_   = 0.0;
    double       entry_beta_     = 0.0;

    double       cum_pnl_        = 0.0;
    double       peak_pnl_       = 0.0;
    double       max_drawdown_   = 0.0;

    std::vector<TickRecord> log_;

    double markToMarket(double current_spread, double current_beta) const noexcept;
};

} // namespace qts
