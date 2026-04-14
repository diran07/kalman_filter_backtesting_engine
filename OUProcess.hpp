/**
 * @file OUProcess.hpp
 * @brief Ornstein-Uhlenbeck parameter estimator and z-score signal generator.
 *
 * The OU process models the mean-reverting spread s_t:
 *
 *   ds_t = κ (μ − s_t) dt + σ dW_t
 *
 * Parameters are estimated via Maximum Likelihood on a rolling window:
 *   κ  — mean-reversion speed  (units: 1/time; higher ⟹ faster reversion)
 *   μ  — long-run mean         (should be ≈ 0 for a stationary spread)
 *   σ  — diffusion coefficient (volatility of the spread)
 *
 * The z-score z_t = (s_t − μ) / σ_eq, where σ_eq = σ/√(2κ) is the
 * equilibrium standard deviation, is the primary trading signal.
 *
 * Time Complexity : O(N) for parameter fitting (single-pass regression)
 * Space Complexity: O(N) for the rolling window buffer
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#pragma once

#include <deque>
#include <cmath>
#include <cstddef>
#include <utility>

namespace qts {

/**
 * @class OUProcess
 * @brief Rolling-window OU parameter estimator and z-score calculator.
 *
 * Maintains a fixed-length deque of spread observations and re-fits
 * OU parameters on every call to update().  The AR(1) OLS estimator
 * maps directly to {κ, μ, σ} via the Euler-Maruyama discretisation:
 *
 *   s_{t+1} − s_t = a + b * s_t + ε_t
 *   ⟹  κ = −ln(1+b) / Δt,   μ = −a/b,   σ² from residual variance
 */
class OUProcess {
public:
    /**
     * @brief Construct an OUProcess with given window and time step.
     * @param window  Number of observations used for parameter estimation.
     *                Typical: 60–252 (1 month to 1 year of daily data).
     * @param dt      Sampling interval in years (1/252 for daily).
     * @param entry_z Z-score magnitude required to open a position.
     * @param exit_z  Z-score magnitude at which to close a position.
     */
    explicit OUProcess(std::size_t window   = 60,
                       double      dt       = 1.0/252.0,
                       double      entry_z  = 2.0,
                       double      exit_z   = 0.5) noexcept;

    /**
     * @brief Ingest a new spread observation and re-estimate parameters.
     * @param spread  Current spread value (y_t − β_t * x_t).
     * @return        Current z-score.  NaN if window not yet full.
     */
    double update(double spread) noexcept;

    // --- Accessors ---
    [[nodiscard]] double kappa()    const noexcept { return kappa_; }   ///< Reversion speed κ
    [[nodiscard]] double mu()       const noexcept { return mu_; }      ///< Long-run mean μ
    [[nodiscard]] double sigma()    const noexcept { return sigma_; }   ///< Diffusion σ
    [[nodiscard]] double halfLife() const noexcept;                     ///< ln(2)/κ (days if dt=1/252)
    [[nodiscard]] double zScore()   const noexcept { return z_score_; } ///< Latest z-score

    /// Signal: +1 = go long spread, -1 = go short, 0 = hold/flat
    [[nodiscard]] int signal() const noexcept;

    [[nodiscard]] bool windowFull() const noexcept {
        return history_.size() >= window_;
    }

private:
    std::deque<double> history_;
    std::size_t        window_;
    double             dt_;
    double             entry_z_;
    double             exit_z_;

    // Fitted OU parameters
    double kappa_   = 0.0;
    double mu_      = 0.0;
    double sigma_   = 0.0;
    double sigma_eq_ = 0.0;  ///< Equilibrium std = σ / sqrt(2κ)
    double z_score_ = 0.0;

    int    last_signal_ = 0;  ///< Tracks open position for hysteresis

    /// OLS AR(1) fit on current window → updates kappa_, mu_, sigma_
    void fitParameters() noexcept;
};

} // namespace qts
