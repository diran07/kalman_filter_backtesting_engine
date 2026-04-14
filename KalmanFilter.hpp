/**
 * @file KalmanFilter.hpp
 * @brief Adaptive Kalman Filter for dynamic hedge ratio estimation in pairs trading.
 *
 * Tracks the time-varying hedge ratio β between two cointegrated assets (y, x)
 * via the state-space model:
 *
 *   Observation : y_t = β_t * x_t + α_t + ε_t,   ε_t ~ N(0, R)
 *   State Transition: θ_t = θ_{t-1} + w_t,         w_t ~ N(0, Q)
 *
 * where θ_t = [α_t, β_t]' is the 2-D state vector (intercept + slope).
 *
 * Time Complexity : O(1) per tick (fixed-size 2x2 matrix operations)
 * Space Complexity: O(1) — no history retained in the filter itself
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#pragma once

#include <array>
#include <cstddef>

namespace qts {

/**
 * @class KalmanFilter
 * @brief Two-state Kalman filter tracking [intercept, hedge_ratio].
 *
 * Uses fixed-size std::array for all matrix storage to avoid heap
 * allocation and enable stack placement — critical for L1-cache residency
 * in a latency-sensitive hot path.
 */
class KalmanFilter {
public:
    /// 2-element state vector: [alpha, beta]
    using Vec2 = std::array<double, 2>;
    /// 2x2 matrix stored in row-major order
    using Mat2 = std::array<std::array<double, 2>, 2>;

    /**
     * @brief Construct a KalmanFilter with given noise covariances.
     *
     * @param delta      State diffusion constant; controls how fast β can change.
     *                   Larger delta → more responsive but noisier estimate.
     *                   Typical range: [1e-5, 1e-2].
     * @param noise_obs  Observation noise variance R.  Set to estimated
     *                   residual variance of the spread.
     */
    explicit KalmanFilter(double delta = 1e-4, double noise_obs = 1e-3) noexcept;

    /**
     * @brief Update the filter with a new (x, y) observation pair.
     *
     * Runs a full predict-update cycle in O(1).  Zero heap allocation.
     *
     * @param x  Explanatory asset price (e.g. SPY)
     * @param y  Dependent  asset price (e.g. IVV)
     * @return   Scalar innovation / residual: y - ŷ
     */
    double update(double x, double y) noexcept;

    /// Returns current state estimate θ = [alpha, beta]
    [[nodiscard]] const Vec2& state()            const noexcept { return theta_; }
    /// Returns current error covariance matrix P
    [[nodiscard]] const Mat2& covariance()       const noexcept { return P_; }
    /// Convenience: returns estimated hedge ratio β
    [[nodiscard]] double      hedgeRatio()       const noexcept { return theta_[1]; }
    /// Convenience: returns estimated intercept α
    [[nodiscard]] double      intercept()        const noexcept { return theta_[0]; }
    /// Current observation noise variance R
    [[nodiscard]] double      observationNoise() const noexcept { return R_; }

private:
    Vec2   theta_{};          ///< State vector [alpha, beta]
    Mat2   P_{};              ///< Error covariance matrix
    Mat2   Q_{};              ///< Process noise covariance (= delta * I)
    double R_{};              ///< Observation noise variance

    /// mat2x2 + mat2x2
    static Mat2 add(const Mat2& A, const Mat2& B) noexcept;
    /// mat2x2 * mat2x2
    static Mat2 mul(const Mat2& A, const Mat2& B) noexcept;
};

} // namespace qts
