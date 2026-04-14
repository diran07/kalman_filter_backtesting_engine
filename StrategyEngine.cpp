/**
 * @file StrategyEngine.cpp
 * @brief Pairs trading strategy consumer: Kalman + OU signal generation and PnL accounting.
 *
 * PnL Model (simplified for a spread trade):
 *   On entry (signal transitions to ±1):
 *     direction = +1 means  long  Y, short β*X
 *     direction = -1 means  short Y, long  β*X
 *
 *   Unrealised PnL per unit notional:
 *     PnL = direction * (current_spread − entry_spread) * notional
 *
 * Time Complexity : O(N) per tick (N = OU window, dominated by fitParameters)
 * Space Complexity: O(T) for the PnL log (T = total ticks processed)
 */

#include "StrategyEngine.hpp"
#include <cmath>
#include <numeric>
#include <algorithm>

namespace qts {

StrategyEngine::StrategyEngine(Buffer&     buffer,
                               double      kf_delta,
                               std::size_t ou_window,
                               double      entry_z,
                               double      exit_z,
                               double      notional) noexcept
    : buffer_(buffer)
    , kf_(kf_delta)
    , ou_(ou_window, 1.0/252.0, entry_z, exit_z)
    , notional_(notional)
{
    log_.reserve(65536);  // pre-allocate: avoid realloc in hot path
}

// ---------------------------------------------------------------------------
// Main processing loop — called from the consumer thread
// ---------------------------------------------------------------------------

std::size_t StrategyEngine::process(std::size_t max_ticks) noexcept {
    std::size_t processed = 0;

    for (std::size_t i = 0; i < max_ticks; ++i) {
        auto maybe_tick = buffer_.pop();
        if (!maybe_tick) break;

        const Tick& tick = *maybe_tick;
        if (!tick.valid) continue;

        // 1. Kalman update → hedge ratio β
        kf_.update(tick.price_x, tick.price_y);
        const double beta   = kf_.hedgeRatio();
        const double alpha  = kf_.intercept();

        // 2. Compute spread
        const double spread = tick.price_y - beta * tick.price_x - alpha;

        // 3. OU update → z-score
        const double z = ou_.update(spread);

        // 4. Determine raw signal from OU (handles hysteresis internally)
        const int raw_signal = ou_.signal();

        // 5. Position management
        double unrealised = 0.0;

        if (current_signal_ == 0 && raw_signal != 0) {
            // Open new position
            current_signal_ = raw_signal;
            entry_spread_   = spread;
            entry_beta_     = beta;

        } else if (current_signal_ != 0) {
            unrealised = markToMarket(spread, beta);

            if (raw_signal == 0) {
                // Close position → realise PnL
                cum_pnl_      += unrealised;
                current_signal_ = 0;
                unrealised      = 0.0;

                // Track drawdown
                peak_pnl_ = std::max(peak_pnl_, cum_pnl_);
                const double dd = peak_pnl_ - cum_pnl_;
                max_drawdown_ = std::max(max_drawdown_, dd);
            }
        }

        log_.push_back({
            tick.timestamp_ns,
            tick.price_x,
            tick.price_y,
            beta,
            spread,
            std::isnan(z) ? 0.0 : z,
            current_signal_,
            unrealised,
            cum_pnl_ + unrealised
        });

        ++processed;
    }

    return processed;
}

// ---------------------------------------------------------------------------
// Mark-to-market
// ---------------------------------------------------------------------------

double StrategyEngine::markToMarket(double current_spread,
                                    double /*current_beta*/) const noexcept {
    // Spread PnL: long spread appreciates when spread widens
    return static_cast<double>(current_signal_) *
           (current_spread - entry_spread_) * notional_;
}

// ---------------------------------------------------------------------------
// Summary statistics
// ---------------------------------------------------------------------------

double StrategyEngine::finalPnL() const noexcept {
    return log_.empty() ? 0.0 : log_.back().cum_pnl;
}

double StrategyEngine::maxDrawdown() const noexcept {
    return max_drawdown_;
}

double StrategyEngine::sharpeRatio() const noexcept {
    if (log_.size() < 2) return 0.0;

    // Compute per-tick PnL changes
    std::vector<double> returns;
    returns.reserve(log_.size() - 1);
    for (std::size_t i = 1; i < log_.size(); ++i)
        returns.push_back(log_[i].cum_pnl - log_[i-1].cum_pnl);

    const double N   = static_cast<double>(returns.size());
    const double sum = std::accumulate(returns.begin(), returns.end(), 0.0);
    const double mean = sum / N;

    double var = 0.0;
    for (double r : returns) var += (r - mean) * (r - mean);
    var /= N;

    const double std_dev = std::sqrt(var);
    if (std_dev < 1e-12) return 0.0;

    // Annualise: assuming 390 ticks per day (1-minute bars), 252 trading days
    constexpr double annualisation = std::sqrt(390.0 * 252.0);
    return (mean / std_dev) * annualisation;
}

} // namespace qts
