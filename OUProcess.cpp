/**
 * @file OUProcess.cpp
 * @brief Ornstein-Uhlenbeck parameter estimation via AR(1) OLS regression.
 *
 * The Euler-Maruyama discretisation of ds = κ(μ−s)dt + σdW gives:
 *   Δs_t = (κμ)Δt − κΔt·s_{t-1} + ε
 *        =  a      + b · s_{t-1} + ε      (AR(1) form)
 *
 * OLS on {s_{t-1}, Δs_t} pairs yields â, b̂, σ̂_ε, from which:
 *   κ̂ = −b̂/Δt,   μ̂ = â / (κ̂·Δt),   σ̂ = σ̂_ε / √Δt
 *
 * Time Complexity : O(N) per update (single-pass OLS, N = window size)
 * Space Complexity: O(N) for the deque
 */

#include "OUProcess.hpp"
#include <cmath>
#include <numeric>
#include <limits>

namespace qts {

OUProcess::OUProcess(std::size_t window, double dt,
                     double entry_z, double exit_z) noexcept
    : window_(window), dt_(dt), entry_z_(entry_z), exit_z_(exit_z)
{}

// ---------------------------------------------------------------------------
// Main update
// ---------------------------------------------------------------------------

double OUProcess::update(double spread) noexcept {
    history_.push_back(spread);
    if (history_.size() > window_) history_.pop_front();

    if (!windowFull()) {
        z_score_ = std::numeric_limits<double>::quiet_NaN();
        return z_score_;
    }

    fitParameters();

    // z-score relative to equilibrium distribution
    if (sigma_eq_ > 1e-12)
        z_score_ = (spread - mu_) / sigma_eq_;
    else
        z_score_ = 0.0;

    return z_score_;
}

// ---------------------------------------------------------------------------
// AR(1) OLS parameter fitting  —  O(N) single-pass Welford-style
// ---------------------------------------------------------------------------

void OUProcess::fitParameters() noexcept {
    const std::size_t N = history_.size() - 1;  // number of (lag, diff) pairs

    // Accumulators for OLS: fit  Δs = a + b*s_{lag}
    double sum_x  = 0.0, sum_y  = 0.0;
    double sum_xx = 0.0, sum_xy = 0.0;

    for (std::size_t i = 0; i < N; ++i) {
        const double x = history_[i];           // s_{t-1}
        const double y = history_[i+1] - x;     // Δs_t
        sum_x  += x;
        sum_y  += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }

    const double dN   = static_cast<double>(N);
    const double denom = dN * sum_xx - sum_x * sum_x;

    if (std::abs(denom) < 1e-12) return;  // degenerate / flat series

    const double b = (dN * sum_xy - sum_x * sum_y) / denom;
    const double a = (sum_y - b * sum_x) / dN;

    // Map AR(1) coefficients back to OU parameters
    kappa_ = -b / dt_;
    if (kappa_ < 1e-8) kappa_ = 1e-8;          // clamp: must be positive
    mu_    = a / (kappa_ * dt_);

    // Residual std → σ of the continuous OU process
    double ss_res = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double x   = history_[i];
        const double y   = history_[i+1] - x;
        const double yhat = a + b * x;
        const double r   = y - yhat;
        ss_res += r * r;
    }
    const double sigma_eps = std::sqrt(ss_res / static_cast<double>(N - 2 + 1e-12));
    sigma_   = sigma_eps / std::sqrt(dt_);

    // Equilibrium std:  σ_eq = σ / sqrt(2κ)
    sigma_eq_ = sigma_ / std::sqrt(2.0 * kappa_);
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

double OUProcess::halfLife() const noexcept {
    return (kappa_ > 1e-12) ? std::log(2.0) / kappa_ : std::numeric_limits<double>::infinity();
}

int OUProcess::signal() const noexcept {
    if (std::isnan(z_score_)) return 0;

    // Hysteresis band: open on |z| > entry_z, close on |z| < exit_z
    if (last_signal_ == 0) {
        if (z_score_ >  entry_z_) return -1;  // short the spread
        if (z_score_ < -entry_z_) return +1;  // long  the spread
        return 0;
    }
    // Already in a position — hold until mean reversion
    if (last_signal_ == +1 && z_score_ >= -exit_z_) return +1;
    if (last_signal_ == -1 && z_score_ <=  exit_z_) return -1;
    return 0;  // exit
}

} // namespace qts
