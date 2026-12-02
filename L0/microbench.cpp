// microbench.cpp — L0 microbenchmark for multicore interference (C++17)
//
// One run = one row of measurements.csv:
//   the "victim" workload is timed alone (solo) and with N co-runner threads
//   (co-run), interleaved `reps` times so CPU frequency drift cancels out.
//
// Build (Windows, pick one; never use -ffast-math / /fp:fast):
//   MSVC : cl /O2 /EHsc /std:c++17 microbench.cpp
//   MinGW: g++ -O2 -std=c++17 microbench.cpp -o microbench.exe
// Also builds on Linux for testing: g++ -O2 -std=c++17 -pthread microbench.cpp -o microbench
//
// Modes:
//   microbench --topo                      print CPU topology + cache sizes (JSON)
//   microbench --bw  [workload opts]       solo bandwidth of one workload in GB/s
//   microbench --header                    print the CSV header
//   microbench [workload opts] [co opts]   measure one row (CSV line on stdout)
//
// Workload opts (victim):  --ws BYTES --pattern seq|strided|gather|chase
//                          --stride BYTES --compute ITERS
//                          --chains K   (chase only: 1|2|4|8|16 independent chains = MLP)
// Co-runner opts:          --n-co N --co-ws BYTES --co-pattern P --co-stride BYTES --co-chains K
// Placement / timing:      --cores 2,4,6,...  (first = victim, rest = co-runners)
//                          --reps 3 --target-ms 200 --warm-ms 50 --seed 1
 
#ifdef _WIN32
#  define NOMINMAX
#  include <windows.h>
#else
#  include <pthread.h>
#  include <sched.h>
#endif
 
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
 
using Clock = std::chrono::steady_clock;  // QueryPerformanceCounter on Windows
 
static volatile uint64_t g_sink = 0;  // keeps the compiler from deleting loops
 
// ---------------------------------------------------------------- platform --
static void pin_current_thread(int core) {
#ifdef _WIN32
    DWORD_PTR mask = (DWORD_PTR)1 << core;
    if (SetThreadAffinityMask(GetCurrentThread(), mask) == 0)
        throw std::runtime_error("SetThreadAffinityMask failed for core " + std::to_string(core));
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
        throw std::runtime_error("pthread_setaffinity_np failed for core " + std::to_string(core));
#endif
}
 
static void raise_process_priority() {
#ifdef _WIN32
    // HIGH, not REALTIME: REALTIME can starve the OS and freeze the laptop.
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif
}
 
static void print_topology() {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (!GetLogicalProcessorInformation(info.data(), &len)) {
        std::printf("{\"error\":\"GetLogicalProcessorInformation failed\"}\n");
        return;
    }
    std::printf("{\n  \"physical_cores\": [");
    bool first = true;
    for (auto& e : info) {
        if (e.Relationship != RelationProcessorCore) continue;
        std::printf("%s\n    [", first ? "" : ",");
        first = false;
        bool f2 = true;
        for (int b = 0; b < 64; ++b)
            if (e.ProcessorMask & ((ULONG_PTR)1 << b)) { std::printf("%s%d", f2 ? "" : ", ", b); f2 = false; }
        std::printf("]");
    }
    std::printf("\n  ],\n  \"caches\": [");
    first = true;
    for (auto& e : info) {
        if (e.Relationship != RelationCache) continue;
        const char* type = e.Cache.Type == CacheData ? "data" : e.Cache.Type == CacheInstruction ? "instruction" : "unified";
        int sharers = 0;
        for (int b = 0; b < 64; ++b) if (e.ProcessorMask & ((ULONG_PTR)1 << b)) ++sharers;
        std::printf("%s\n    {\"level\": %d, \"type\": \"%s\", \"size_bytes\": %lu, \"line_bytes\": %u, \"shared_by_logical\": %d}",
                    first ? "" : ",", (int)e.Cache.Level, type, (unsigned long)e.Cache.Size, (unsigned)e.Cache.LineSize, sharers);
        first = false;
    }
    std::printf("\n  ],\n  \"logical_processors\": %u\n}\n", std::thread::hardware_concurrency());
#else
    std::printf("{\"logical_processors\": %u, \"note\": \"topology report is Windows-only; use lscpu on Linux\"}\n",
                std::thread::hardware_concurrency());
#endif
}
 
// ---------------------------------------------------------------- workload --
enum class Pattern { Seq, Strided, Gather, Chase };
 
static Pattern parse_pattern(const std::string& s) {
    if (s == "seq") return Pattern::Seq;
    if (s == "strided") return Pattern::Strided;
    if (s == "gather") return Pattern::Gather;
    if (s == "chase") return Pattern::Chase;
    throw std::runtime_error("unknown pattern: " + s);
}
 
static const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::Seq: return "seq";
        case Pattern::Strided: return "strided";
        case Pattern::Gather: return "gather";
        case Pattern::Chase: return "chase";
    }
    return "?";
}
 
static constexpr size_t kLineElems = 8;  // 64-byte line / 8-byte element
 
// Dependent floating-point chain: `iters` ops that cannot be vectorized away.
static inline double burn(double x, int iters) {
    for (int k = 0; k < iters; ++k) x = x * 1.0000001 + 1e-9;
    return x;
}
 
static constexpr int kMaxChains = 16;
 
struct Workload {
    Pattern pattern = Pattern::Seq;
    size_t ws_bytes = 1 << 20;
    size_t stride_bytes = 64;
    int compute_iters = 0;
    int chains = 1;  // chase only: independent chains per thread = software MLP
 
    std::vector<uint64_t> data;  // the working set
    std::vector<uint32_t> idx;   // gather only: random order of cache lines
    size_t n = 0, nlines = 0;
 
    // Walk state, kept across calls so a co-runner can run in chunks.
    size_t pos = 0, off = 0, k = 0;
    size_t cpos[kMaxChains] = {};
    double acc = 1.0;
 
    void init(uint64_t seed) {
        n = std::max<size_t>(ws_bytes / sizeof(uint64_t), kLineElems * 2);
        n -= n % kLineElems;
        nlines = n / kLineElems;
        data.assign(n, 1);
        std::mt19937_64 rng(seed);
        if (pattern == Pattern::Gather) {
            idx.resize(nlines);
            std::iota(idx.begin(), idx.end(), 0u);
            std::shuffle(idx.begin(), idx.end(), rng);
        } else if (pattern == Pattern::Chase) {
            // Sattolo's algorithm: one random cycle through every cache line.
            std::vector<uint32_t> perm(nlines);
            std::iota(perm.begin(), perm.end(), 0u);
            for (size_t i = nlines - 1; i > 0; --i) {
                std::uniform_int_distribution<size_t> d(0, i - 1);
                std::swap(perm[i], perm[d(rng)]);
            }
            for (size_t i = 0; i < nlines; ++i)
                data[(size_t)i * kLineElems] = (uint64_t)perm[i] * kLineElems;
            // Start the K chains evenly spaced along that single cycle,
            // so they never catch up with each other.
            const size_t gap = std::max<size_t>(nlines / chains, 1);
            size_t p = 0;
            for (int c = 0; c < chains; ++c) {
                cpos[c] = p;
                for (size_t s = 0; s < gap; ++s) p = (size_t)data[p];
            }
        }
        pos = off = k = 0;
    }
 
    // Bytes of memory traffic one access stands for (used only for --bw).
    double bytes_per_access() const {
        switch (pattern) {
            case Pattern::Seq: return 8.0;
            case Pattern::Strided: return (double)std::min<size_t>(std::max<size_t>(stride_bytes, 8), 64);
            default: return 64.0;
        }
    }
 
    // K chains with K known at compile time: the positions live in registers,
    // so the chains really run in parallel (the v2 bug was the opposite).
    template <int K>
    uint64_t chase_k(size_t count, double& a) {
        size_t p[K];
        for (int c = 0; c < K; ++c) p[c] = cpos[c];
        const uint64_t* d = data.data();
        const int cw = compute_iters * K;  // same compute per access as K = 1
        const size_t iters = (count + K - 1) / K;
        for (size_t i = 0; i < iters; ++i) {
#pragma GCC unroll 16
            for (int c = 0; c < K; ++c) p[c] = (size_t)d[p[c]];
            if (cw) a = burn(a, cw);
        }
        uint64_t sum = 0;
        for (int c = 0; c < K; ++c) { cpos[c] = p[c]; sum += p[c]; }
        return sum;
    }
 
    // Perform `count` accesses. Walk state is copied into locals first so the
    // compiler can keep it in registers (no false store-to-load dependencies).
    void run(size_t count) {
        uint64_t sum = 0;
        double a = acc;
        const int c = compute_iters;
        const uint64_t* d = data.data();
        switch (pattern) {
            case Pattern::Seq: {
                size_t p = pos;
                for (size_t i = 0; i < count; ++i) {
                    sum += d[p];
                    if (++p == n) p = 0;
                    if (c) a = burn(a, c);
                }
                pos = p;
                break;
            }
            case Pattern::Strided: {
                const size_t step = std::max<size_t>(stride_bytes / sizeof(uint64_t), 1);
                size_t p = pos, o = off;
                for (size_t i = 0; i < count; ++i) {
                    sum += d[p];
                    p += step;
                    if (p >= n) {  // next pass starts one element later, so every line gets touched
                        if (++o >= step) o = 0;
                        p = o;
                    }
                    if (c) a = burn(a, c);
                }
                pos = p;
                off = o;
                break;
            }
            case Pattern::Gather: {  // independent loads: high memory-level parallelism
                const uint32_t* ix = idx.data();
                size_t j = k;
                for (size_t i = 0; i < count; ++i) {
                    sum += d[(size_t)ix[j] * kLineElems];
                    if (++j == nlines) j = 0;
                    if (c) a = burn(a, c);
                }
                k = j;
                break;
            }
            case Pattern::Chase:  // dependent loads: `chains` misses outstanding at a time
                switch (chains) {
                    case 1: sum = chase_k<1>(count, a); break;
                    case 2: sum = chase_k<2>(count, a); break;
                    case 4: sum = chase_k<4>(count, a); break;
                    case 8: sum = chase_k<8>(count, a); break;
                    case 16: sum = chase_k<16>(count, a); break;
                    default: throw std::runtime_error("--chains must be 1, 2, 4, 8 or 16");
                }
                break;
        }
        acc = a;
        g_sink += sum + (uint64_t)a;
    }
 
    void spin(const std::atomic<bool>& stop) {
        while (!stop.load(std::memory_order_relaxed)) run(1 << 14);
    }
};
 
static double time_ns(Workload& w, size_t count) {
    auto t0 = Clock::now();
    w.run(count);
    auto t1 = Clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count();
}
 
// ---------------------------------------------------------------- options --
struct Options {
    std::string mode = "measure";
    Workload victim;
    int n_co = 0;
    Workload co;
    std::vector<int> cores{2, 4, 6, 8, 10, 12, 14, 0};
    int reps = 3;
    double target_ms = 200, warm_ms = 50;
    uint64_t seed = 1;
};
 
static std::vector<int> parse_cores(const std::string& s) {
    std::vector<int> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find(',', start);
        if (end == std::string::npos) end = s.size();
        out.push_back(std::stoi(s.substr(start, end - start)));
        start = end + 1;
    }
    return out;
}
 
static Options parse(int argc, char** argv) {
    Options o;
    o.co.pattern = Pattern::Gather;
    o.co.ws_bytes = 128ull << 20;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--topo") o.mode = "topo";
        else if (a == "--bw") o.mode = "bw";
        else if (a == "--header") o.mode = "header";
        else if (a == "--ws") o.victim.ws_bytes = std::stoull(next());
        else if (a == "--pattern") o.victim.pattern = parse_pattern(next());
        else if (a == "--stride") o.victim.stride_bytes = std::stoull(next());
        else if (a == "--compute") o.victim.compute_iters = std::stoi(next());
        else if (a == "--chains") o.victim.chains = std::stoi(next());
        else if (a == "--n-co") o.n_co = std::stoi(next());
        else if (a == "--co-ws") o.co.ws_bytes = std::stoull(next());
        else if (a == "--co-pattern") o.co.pattern = parse_pattern(next());
        else if (a == "--co-stride") o.co.stride_bytes = std::stoull(next());
        else if (a == "--co-chains") o.co.chains = std::stoi(next());
        else if (a == "--cores") o.cores = parse_cores(next());
        else if (a == "--reps") o.reps = std::stoi(next());
        else if (a == "--target-ms") o.target_ms = std::stod(next());
        else if (a == "--warm-ms") o.warm_ms = std::stod(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else throw std::runtime_error("unknown option: " + a);
    }
    for (int k : {o.victim.chains, o.co.chains})
        if (k != 1 && k != 2 && k != 4 && k != 8 && k != 16)
            throw std::runtime_error("--chains / --co-chains must be 1, 2, 4, 8 or 16");
    if (o.n_co + 1 > (int)o.cores.size())
        throw std::runtime_error("--cores lists " + std::to_string(o.cores.size()) +
                                 " cores but victim + n-co needs " + std::to_string(o.n_co + 1));
    return o;
}
 
// ------------------------------------------------------------------ main ----
static size_t calibrate(Workload& w, double target_ms) {
    size_t count = 1 << 16;
    w.run(count);  // warm-up: page in the working set, let the clock ramp
    for (int tries = 0; tries < 30; ++tries) {
        double ms = time_ns(w, count) / 1e6;
        if (ms >= target_ms * 0.9) return count;
        double scale = ms > 0.01 ? target_ms / ms : 16.0;
        count = (size_t)(count * std::min(scale * 1.05, 16.0));
    }
    return count;
}
 
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}
 
static double stdev(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size(), s = 0;
    for (double x : v) s += (x - mean) * (x - mean);
    return std::sqrt(s / (v.size() - 1));
}
 
int main(int argc, char** argv) {
    try {
        Options o = parse(argc, argv);
        if (o.mode == "topo") { print_topology(); return 0; }
        if (o.mode == "header") {
            std::printf("working_set_bytes,access_pattern,stride,chains,compute_iters,compute_ratio,n_corunners,"
                        "co_ws_bytes,co_pattern,accesses,c_solo_ns,c_multi_ns,slowdown,slowdown_std\n");
            return 0;
        }
 
        raise_process_priority();
        pin_current_thread(o.cores[0]);
        o.victim.init(o.seed);
 
        if (o.mode == "bw") {
            size_t count = calibrate(o.victim, o.target_ms);
            std::vector<double> gbs;
            for (int r = 0; r < o.reps; ++r)
                gbs.push_back(count * o.victim.bytes_per_access() / time_ns(o.victim, count));  // bytes/ns == GB/s
            std::printf("%.3f\n", median(gbs));
            return 0;
        }
 
        // compute_ratio: share of solo time that is not memory access.
        // Approximate, since an out-of-order core overlaps compute with misses.
        size_t count = calibrate(o.victim, o.target_ms);
        double compute_ratio = 0.0;
        if (o.victim.compute_iters > 0) {
            Workload mem_only = o.victim;
            mem_only.compute_iters = 0;
            double t_mem = time_ns(mem_only, count), t_all = time_ns(o.victim, count);
            compute_ratio = std::clamp(1.0 - t_mem / t_all, 0.0, 1.0);
        }
 
        std::vector<Workload> cos(o.n_co, o.co);
        for (int i = 0; i < o.n_co; ++i) cos[i].init(o.seed + 1000 + i);
 
        std::vector<double> solo, multi, ratio;
        for (int r = 0; r < o.reps; ++r) {
            double t_solo = time_ns(o.victim, count);
 
            double t_multi = t_solo;
            if (o.n_co > 0) {
                std::atomic<bool> stop{false};
                std::atomic<int> ready{0};
                std::vector<std::thread> th;
                for (int i = 0; i < o.n_co; ++i)
                    th.emplace_back([&, i] {
                        pin_current_thread(o.cores[1 + i]);
                        ready.fetch_add(1);
                        cos[i].spin(stop);
                    });
                while (ready.load() < o.n_co) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(o.warm_ms));
                t_multi = time_ns(o.victim, count);
                stop.store(true);
                for (auto& t : th) t.join();
            }
            solo.push_back(t_solo / count);
            multi.push_back(t_multi / count);
            ratio.push_back(t_multi / t_solo);
        }
 
        std::printf("%zu,%s,%zu,%d,%d,%.4f,%d,%zu,%s,%zu,%.4f,%.4f,%.4f,%.4f\n",
                    o.victim.ws_bytes, pattern_name(o.victim.pattern),
                    o.victim.pattern == Pattern::Strided ? o.victim.stride_bytes : (size_t)0,
                    o.victim.pattern == Pattern::Chase ? o.victim.chains : 0,
                    o.victim.compute_iters, compute_ratio, o.n_co,
                    o.n_co ? o.co.ws_bytes : (size_t)0, o.n_co ? pattern_name(o.co.pattern) : "none",
                    count, median(solo), median(multi), median(ratio), stdev(ratio));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}