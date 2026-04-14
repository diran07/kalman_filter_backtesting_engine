##############################################################################
# CMakeLists.txt — Pairs Trading Backtester
#
# Requires: CMake >= 3.20, C++20, optional PyBind11
#
# Build (Release):
#   cmake -B build -DCMAKE_BUILD_TYPE=Release [-DBUILD_PYTHON_BINDINGS=ON]
#   cmake --build build -j$(nproc)
#
# Low-Latency Compiler Flags Rationale:
#   -O3           Full optimisation (loop unrolling, vectorisation)
#   -march=native Use all ISA extensions of the build host (AVX2/AVX512)
#   -fno-rtti     Disable RTTI — reduces binary size, improves I-cache
#   -fno-exceptions  No exception overhead in hot paths
#   -DNDEBUG      Disable assertions in production
##############################################################################

cmake_minimum_required(VERSION 3.20)
project(PairsTradingEngine LANGUAGES CXX VERSION 1.0.0)

set(CMAKE_CXX_STANDARD          20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)   # strict ISO C++20

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(BUILD_PYTHON_BINDINGS "Build PyBind11 Python extension module" OFF)
option(ENABLE_ASAN           "Enable AddressSanitizer (debug only)"   OFF)

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
add_compile_options(
    -O3
    -march=native
    -fno-rtti
    -fno-exceptions
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
)

if(ENABLE_ASAN)
    add_compile_options(-fsanitize=address,undefined -g)
    add_link_options(  -fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Core library (shared between the binary and the Python extension)
# ---------------------------------------------------------------------------
set(CORE_SOURCES
    src/KalmanFilter.cpp
    src/OUProcess.cpp
    src/MarketDataHandler.cpp
    src/StrategyEngine.cpp
)

add_library(pairs_trading_core STATIC ${CORE_SOURCES})

target_include_directories(pairs_trading_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(pairs_trading_core PUBLIC
    m          # libm — std::sqrt, std::log, etc.
)

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
add_executable(pairs_trader src/main.cpp)
target_link_libraries(pairs_trader PRIVATE pairs_trading_core)

# Enable LTO for the release binary (link-time inlining across TUs)
set_target_properties(pairs_trader PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION $<IF:$<CONFIG:Release>,TRUE,FALSE>)

# ---------------------------------------------------------------------------
# Python extension (optional)
# ---------------------------------------------------------------------------
if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

    # Prefer a local pybind11 directory; fall back to pip-installed
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/pybind11/CMakeLists.txt")
        add_subdirectory(extern/pybind11)
    else()
        find_package(pybind11 REQUIRED)
    endif()

    pybind11_add_module(pairs_trading_py
        src/pybind_wrapper.cpp
    )
    target_link_libraries(pairs_trading_py PRIVATE pairs_trading_core)

    # Install the .so next to the Python source
    install(TARGETS pairs_trading_py
            LIBRARY DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/python)
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS pairs_trader RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/pairs_trading)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
message(STATUS "=== Pairs Trading Engine ===")
message(STATUS "  Build type          : ${CMAKE_BUILD_TYPE}")
message(STATUS "  Python bindings     : ${BUILD_PYTHON_BINDINGS}")
message(STATUS "  AddressSanitizer    : ${ENABLE_ASAN}")
message(STATUS "  C++ standard        : ${CMAKE_CXX_STANDARD}")
