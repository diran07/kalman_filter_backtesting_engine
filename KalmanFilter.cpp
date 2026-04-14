/**
 * @file KalmanFilter.cpp
 * @brief Implementation of the adaptive Kalman Filter for hedge ratio tracking.
 *
 * All arithmetic uses std::array<double,N> to keep data on the stack and
 * avoid any dynamic memory allocation — a hard requirement in low-latency paths.
 *
 * Time Complexity : O(1) per update (constant 2×2 operations)
 * Space Complexity: O(1)
 */

#include "KalmanFilter.hpp"

namespace qts {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

KalmanFilter::KalmanFilter(double delta, double noise_obs) noexcept
    : R_(noise_obs)
{
    // Initialise state: α=0, β=1 (unit hedge, neutral prior)
    theta_ = {0.0, 1.0};

    // P = I (high initial uncertainty — let the data speak quickly)
    P_ = {{{1.0, 0.0}, {0.0, 1.0}}};

    // Q = delta * I  (isotropic random-walk diffusion on the state)
    Q_ = {{{delta, 0.0}, {0.0, delta}}};
}

// ---------------------------------------------------------------------------
// Core predict-update cycle
// ---------------------------------------------------------------------------

double KalmanFilter::update(double x, double y) noexcept {
    // ------------------------------------------------------------------
    // Observation vector F_t = [1, x_t]  (intercept + slope regressor)
    // We use a 2-element array to avoid heap allocation.
    // ------------------------------------------------------------------
    const Vec2 F = {1.0, x};

    // ------------------------------------------------------------------
    // PREDICT STEP
    //   θ_{t|t-1} = θ_{t-1}   (random-walk: A=I, so no change)
    //   P_{t|t-1} = P_{t-1} + Q
    // ------------------------------------------------------------------
    P_ = add(P_, Q_);

    // ------------------------------------------------------------------
    // INNOVATION (scalar, since observation is 1-D)
    //   ŷ_t = F_t' θ_{t|t-1}
    //   e_t = y_t − ŷ_t
    // ------------------------------------------------------------------
    const double y_hat = F[0] * theta_[0] + F[1] * theta_[1];
    const double e     = y - y_hat;

    // ------------------------------------------------------------------
    // INNOVATION COVARIANCE (scalar S)
    //   S = F_t' P_{t|t-1} F_t + R
    //
    //   P*F (matrix-vector product, result is Vec2):
    // ------------------------------------------------------------------
    const Vec2 PF = {
        P_[0][0] * F[0] + P_[0][1] * F[1],
        P_[1][0] * F[0] + P_[1][1] * F[1]
    };
    const double S = F[0] * PF[0] + F[1] * PF[1] + R_;

    // ------------------------------------------------------------------
    // KALMAN GAIN  K = P F / S   (Vec2, zero-division guard)
    // ------------------------------------------------------------------
    const double S_inv = (S > 1e-12) ? 1.0 / S : 0.0;
    const Vec2 K = {PF[0] * S_inv, PF[1] * S_inv};

    // ------------------------------------------------------------------
    // UPDATE STEP
    //   θ_{t} = θ_{t|t-1} + K e_t
    //   P_{t} = (I − K F') P_{t|t-1}   [Joseph form for symmetry]
    // ------------------------------------------------------------------
    theta_[0] += K[0] * e;
    theta_[1] += K[1] * e;

    // (I - K F') as a 2×2 matrix
    const Mat2 IKF = {{
        {1.0 - K[0] * F[0],    -K[0] * F[1]},
        {   -K[1] * F[0],  1.0 - K[1] * F[1]}
    }};
    P_ = mul(IKF, P_);

    return e;  // innovation / spread residual
}

// ---------------------------------------------------------------------------
// Matrix helpers (inlined at compile time for hot-path elimination)
// ---------------------------------------------------------------------------

KalmanFilter::Mat2 KalmanFilter::add(const Mat2& A, const Mat2& B) noexcept {
    return {{
        {A[0][0]+B[0][0], A[0][1]+B[0][1]},
        {A[1][0]+B[1][0], A[1][1]+B[1][1]}
    }};
}

KalmanFilter::Mat2 KalmanFilter::mul(const Mat2& A, const Mat2& B) noexcept {
    return {{
        {A[0][0]*B[0][0] + A[0][1]*B[1][0],  A[0][0]*B[0][1] + A[0][1]*B[1][1]},
        {A[1][0]*B[0][0] + A[1][1]*B[1][0],  A[1][0]*B[0][1] + A[1][1]*B[1][1]}
    }};
}

} // namespace qts
