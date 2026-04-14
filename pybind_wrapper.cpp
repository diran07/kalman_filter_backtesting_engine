/**
 * @file pybind_wrapper.cpp
 * @brief PyBind11 bindings exposing the C++ backtester to Python.
 *
 * Build (after configuring CMake with -DBUILD_PYTHON_BINDINGS=ON):
 *   cmake --build build --target pairs_trading_py
 *
 * Usage in Python:
 *   import pairs_trading_py as pt
 *
 *   engine = pt.run_backtest(csv_path="", kf_delta=1e-4,
 *                            ou_window=60, entry_z=2.0,
 *                            exit_z=0.5, notional=1e6)
 *   df = engine.to_dataframe()   # returns a list of dicts → pd.DataFrame
 *
 * Time Complexity : O(T * N) same as C++ backend
 * Space Complexity: O(T) for the returned log
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "KalmanFilter.hpp"
#include "OUProcess.hpp"
#include "MarketDataHandler.hpp"
#include "StrategyEngine.hpp"

#include <atomic>
#include <thread>
#include <vector>
#include <map>
#include <string>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Helper: run a complete backtest and return the StrategyEngine
// ---------------------------------------------------------------------------

static qts::LockFreeCircularBuffer<qts::Tick, 4096> py_buffer;

std::vector<std::map<std::string, double>>
run_backtest_impl(const std::string& csv_path,
                  double      kf_delta,
                  std::size_t ou_window,
                  double      entry_z,
                  double      exit_z,
                  double      notional) {

    // Reset buffer between runs (single-process: safe to reconstruct)
    new (&py_buffer) qts::LockFreeCircularBuffer<qts::Tick, 4096>{};

    std::atomic<bool> done{false};

    qts::StrategyEngine engine{py_buffer, kf_delta, ou_window,
                                entry_z, exit_z, notional};

    // Producer thread
    std::thread prod([&] {
        qts::MarketDataHandler mdh{py_buffer, csv_path, 42};
        while (mdh.hasMore()) {
            if (mdh.emit(256) == 0)
                std::this_thread::yield();
        }
        done.store(true, std::memory_order_release);
    });

    // Consumer (main thread — GIL is released below)
    while (!done.load(std::memory_order_acquire) || !py_buffer.empty())
        engine.process(256);

    prod.join();

    // Convert to Python-friendly list of dicts
    std::vector<std::map<std::string, double>> result;
    result.reserve(engine.log().size());

    for (const auto& r : engine.log()) {
        result.push_back({
            {"timestamp_ns",  static_cast<double>(r.timestamp_ns)},
            {"price_x",       r.price_x},
            {"price_y",       r.price_y},
            {"hedge_ratio",   r.hedge_ratio},
            {"spread",        r.spread},
            {"z_score",       r.z_score},
            {"signal",        static_cast<double>(r.signal)},
            {"position_pnl",  r.position_pnl},
            {"cum_pnl",       r.cum_pnl},
        });
    }
    return result;
}

// ---------------------------------------------------------------------------
// PyBind11 module definition
// ---------------------------------------------------------------------------

PYBIND11_MODULE(pairs_trading_py, m) {
    m.doc() = "Pairs Trading C++ backtester exposed to Python via PyBind11";

    // --- KalmanFilter ---
    py::class_<qts::KalmanFilter>(m, "KalmanFilter")
        .def(py::init<double, double>(),
             py::arg("delta")     = 1e-4,
             py::arg("noise_obs") = 1e-3)
        .def("update",        &qts::KalmanFilter::update,
             "Update filter with new (x, y) observation pair. Returns innovation.")
        .def("hedge_ratio",   &qts::KalmanFilter::hedgeRatio,
             "Current estimated hedge ratio β")
        .def("intercept",     &qts::KalmanFilter::intercept,
             "Current estimated intercept α");

    // --- OUProcess ---
    py::class_<qts::OUProcess>(m, "OUProcess")
        .def(py::init<std::size_t, double, double, double>(),
             py::arg("window")  = 60,
             py::arg("dt")      = 1.0/252.0,
             py::arg("entry_z") = 2.0,
             py::arg("exit_z")  = 0.5)
        .def("update",     &qts::OUProcess::update,
             "Ingest a spread observation. Returns current z-score.")
        .def("kappa",      &qts::OUProcess::kappa)
        .def("mu",         &qts::OUProcess::mu)
        .def("sigma",      &qts::OUProcess::sigma)
        .def("half_life",  &qts::OUProcess::halfLife)
        .def("z_score",    &qts::OUProcess::zScore)
        .def("signal",     &qts::OUProcess::signal);

    // --- run_backtest (full pipeline) ---
    m.def("run_backtest",
          [](const std::string& csv_path,
             double kf_delta, std::size_t ou_window,
             double entry_z,  double exit_z,
             double notional) {
              py::gil_scoped_release release;  // release GIL during C++ work
              return run_backtest_impl(csv_path, kf_delta, ou_window,
                                      entry_z, exit_z, notional);
          },
          py::arg("csv_path")  = "",
          py::arg("kf_delta")  = 1e-4,
          py::arg("ou_window") = 60,
          py::arg("entry_z")   = 2.0,
          py::arg("exit_z")    = 0.5,
          py::arg("notional")  = 1e6,
          "Run a full backtest. Returns list of per-tick dicts.");
}
