/**
 * @file main.cpp
 * @brief Pairs Trading Backtester — multi-threaded producer/consumer entry point.
 *
 * Thread Layout:
 *   Thread 1 (producer) — MarketDataHandler::emit() pushes Ticks into the SPSC queue
 *   Thread 2 (consumer) — StrategyEngine::process() pops Ticks and runs the strategy
 *
 * The two threads communicate exclusively through a LockFreeCircularBuffer<Tick, 4096>
 * — no mutexes, no condition variables.  The producer spins briefly if the buffer is
 * full; in a real system the producer would have CPU affinity pinned and use RDTSC
 * timestamps instead of std::chrono.
 *
 * Build:
 *   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
 *   ./build/pairs_trader [path/to/ticks.csv]
 *
 * Time Complexity : O(T * N) total, where T = ticks, N = OU window
 * Space Complexity: O(T) for the PnL log retained in StrategyEngine
 *
 * @author  Quant Strat Infrastructure Team
 * @version 1.0.0
 */

#include "MarketDataHandler.hpp"
#include "StrategyEngine.hpp"

#include <thread>
#include <atomic>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <string>

// ---------------------------------------------------------------------------
// Shared state between producer and consumer
// ---------------------------------------------------------------------------

static qts::LockFreeCircularBuffer<qts::Tick, 4096> g_buffer;
static std::atomic<bool> g_producer_done{false};

// ---------------------------------------------------------------------------
// Producer thread function
// ---------------------------------------------------------------------------

void producerThread(const std::string& csv_path, uint64_t seed) {
    qts::MarketDataHandler mdh{g_buffer, csv_path, seed};
    while (mdh.hasMore()) {
        const auto pushed = mdh.emit(128);
        if (pushed == 0) {
            // Buffer full — yield to let consumer drain a batch
            std::this_thread::yield();
        }
    }
    g_producer_done.store(true, std::memory_order_release);
    std::cout << "[Producer] Total ticks emitted: " << mdh.totalEmitted() << '\n';
}

// ---------------------------------------------------------------------------
// Consumer thread function
// ---------------------------------------------------------------------------

void consumerThread(qts::StrategyEngine& engine) {
    while (!g_producer_done.load(std::memory_order_acquire) || !g_buffer.empty()) {
        const auto consumed = engine.process(128);
        if (consumed == 0)
            std::this_thread::yield();
    }
}

// ---------------------------------------------------------------------------
// CSV export (for Python visualisation)
// ---------------------------------------------------------------------------

void exportCSV(const qts::StrategyEngine& engine, const std::string& path) {
    std::ofstream out{path};
    out << "timestamp_ns,price_x,price_y,hedge_ratio,spread,z_score,"
           "signal,position_pnl,cum_pnl\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& r : engine.log()) {
        out << r.timestamp_ns << ','
            << r.price_x      << ','
            << r.price_y      << ','
            << r.hedge_ratio  << ','
            << r.spread       << ','
            << r.z_score      << ','
            << r.signal       << ','
            << r.position_pnl << ','
            << r.cum_pnl      << '\n';
    }
    std::cout << "[Export] Wrote " << engine.log().size()
              << " records to " << path << '\n';
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    const std::string csv_path = (argc > 1) ? argv[1] : "";

    std::cout << "=== Pairs Trading Backtester ===\n";
    if (csv_path.empty())
        std::cout << "[Mode] Synthetic correlated GBM (SPY/IVV proxy)\n";
    else
        std::cout << "[Mode] CSV: " << csv_path << '\n';

    // ------------------------------------------------------------------
    // Set up engine (consumer); buffer is global
    // ------------------------------------------------------------------
    qts::StrategyEngine engine{g_buffer,
                               /*kf_delta=*/  1e-4,
                               /*ou_window=*/ 60,
                               /*entry_z=*/   2.0,
                               /*exit_z=*/    0.5,
                               /*notional=*/  1e6};

    // ------------------------------------------------------------------
    // Start threads
    // ------------------------------------------------------------------
    const auto t0 = std::chrono::high_resolution_clock::now();

    std::thread producer{producerThread, csv_path, 42ULL};
    std::thread consumer{consumerThread, std::ref(engine)};

    producer.join();
    consumer.join();

    const auto t1  = std::chrono::high_resolution_clock::now();
    const auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    // ------------------------------------------------------------------
    // Print summary
    // ------------------------------------------------------------------
    std::cout << "\n--- Backtest Results ---\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Ticks processed : " << engine.log().size()          << '\n';
    std::cout << "  Wall time (ms)  : " << ms                           << '\n';
    std::cout << "  Throughput (M/s): "
              << (engine.log().size() / std::max(1LL, ms) / 1000.0)    << '\n';
    std::cout << "  Final PnL       : $" << engine.finalPnL()           << '\n';
    std::cout << "  Max Drawdown    : $" << engine.maxDrawdown()         << '\n';
    std::cout << "  Sharpe Ratio    : "  << engine.sharpeRatio()         << '\n';

    // ------------------------------------------------------------------
    // Export results for Python visualisation
    // ------------------------------------------------------------------
    exportCSV(engine, "backtest_results.csv");

    return 0;
}
