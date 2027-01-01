#include "quantcuda/core.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>

namespace qc {
void benchmark(int assets, int candidates, int scenarios, int repeats, bool gpu) {
    if (assets < 1 || assets > 4096 || candidates < 1 || candidates > 65536 || repeats < 1 || repeats > 1000)
        throw std::runtime_error("invalid benchmark dimensions");
    if (gpu && !cuda_available()) throw std::runtime_error("CUDA requested but unavailable");
    RiskBatch b; b.assets = assets; b.candidates = candidates; b.scenarios = scenarios;
    if (scenarios < 2 || scenarios > 1024) throw std::runtime_error("scenarios must be 2..1024");
    std::mt19937_64 rng(42); std::normal_distribution<double> n(0,0.02);
    b.returns.resize(static_cast<std::size_t>(assets)*scenarios);
    b.weights.resize(static_cast<std::size_t>(assets)*candidates); b.costs.resize(candidates,0.0001);
    for (auto& x : b.returns) x = n(rng);
    for (auto& x : b.weights) x = n(rng)/assets;
    auto reference = risk_cpu(b); // Warm CPU and supply correctness oracle.
    if (gpu) risk_cuda(b);       // Warm context/JIT; excluded from steady-state measurements.
    std::vector<double> cpu_times, kernel_times, total_times;
    double max_error = 0; std::string device = "none";
    for (int r = 0; r < repeats; ++r) {
        auto start = std::chrono::steady_clock::now();
        auto result = risk_cpu(b);
        cpu_times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        // Consume output even with aggressive link-time optimization.
        if (!std::isfinite(result.front().mean)) throw std::runtime_error("invalid CPU result");
        if (gpu) {
            GpuTiming t; auto got = risk_cuda(b,&t);
            kernel_times.push_back(t.kernel_ms); total_times.push_back(t.total_ms); device = t.device;
            for (int p = 0; p < candidates; ++p) {
                max_error = std::max({max_error,std::abs(got[p].mean-reference[p].mean),std::abs(got[p].cvar-reference[p].cvar)});
            }
        }
    }
    if (max_error > 1e-10) throw std::runtime_error("CPU/CUDA parity failed");
    const auto percentile = [](std::vector<double> v, double q) {
        std::sort(v.begin(),v.end()); return v[static_cast<std::size_t>(q*(v.size()-1))];
    };
    std::cout << std::setprecision(10)
              << "assets,candidates,scenarios,repeats,device,cpu_median_ms,cpu_p95_ms,gpu_kernel_median_ms,gpu_total_median_ms,gpu_total_p95_ms,end_to_end_speedup,max_abs_error\n"
              << assets << ',' << candidates << ',' << scenarios << ',' << repeats << ',' << device << ','
              << percentile(cpu_times,0.5) << ',' << percentile(cpu_times,0.95) << ',';
    if (gpu) std::cout << percentile(kernel_times,0.5) << ',' << percentile(total_times,0.5) << ','
                       << percentile(total_times,0.95) << ',' << percentile(cpu_times,0.5)/percentile(total_times,0.5) << ',' << max_error;
    else std::cout << "NA,NA,NA,NA,NA";
    std::cout << '\n';
}
}
int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "quantcuda run --input panel.csv --output results/run [--backend cpu|cuda] [--train 128] [--calibration 32] [--refit 32] [--epochs 80] [--scenarios 256] [--seed 42] [--risk-aversion 0.15]\n"
                         "quantcuda benchmark [--backend cpu|cuda] [--assets 128] [--candidates 512] [--scenarios 256] [--repeats 10]\n";
            return 0;
        }
        std::map<std::string,std::string> args;
        for (int i = 2; i < argc; i += 2) {
            if (i+1 >= argc || std::string(argv[i]).find("--") != 0) throw std::runtime_error("options require values");
            if (!args.emplace(argv[i],argv[i+1]).second) throw std::runtime_error("duplicate option");
        }
        const auto get = [&](const std::string& k, const std::string& fallback) {
            auto it = args.find(k); if (it == args.end()) return fallback;
            auto value = it->second; args.erase(it); return value;
        };
        const auto integer = [&](const std::string& k, int fallback) {
            auto s = get(k,std::to_string(fallback)); std::size_t used = 0;
            int n = std::stoi(s,&used); if (used != s.size()) throw std::runtime_error("invalid integer: "+k); return n;
        };
        const auto decimal = [&](const std::string& k, double fallback) {
            auto s = get(k,std::to_string(fallback)); std::size_t used = 0;
            double n = std::stod(s,&used); if (used != s.size() || !std::isfinite(n)) throw std::runtime_error("invalid number: "+k); return n;
        };
        auto backend = get("--backend","cpu");
        if (backend != "cpu" && backend != "cuda") throw std::runtime_error("backend must be cpu or cuda");
        bool gpu = backend == "cuda";
        std::string command = argv[1];
        if (command == "run") {
            qc::Config cfg; cfg.cuda = gpu;
            auto input = get("--input",""); auto output = get("--output","results/run");
            cfg.train = integer("--train",128); cfg.calibration = integer("--calibration",32);
            cfg.refit = integer("--refit",32); cfg.epochs = integer("--epochs",80);
            cfg.scenarios = integer("--scenarios",256);
            int seed = integer("--seed",42); if (seed < 0) throw std::runtime_error("seed must be nonnegative"); cfg.seed = seed;
            cfg.risk_aversion = decimal("--risk-aversion",0.15);
            if (!args.empty()) throw std::runtime_error("unknown option: "+args.begin()->first);
            qc::research(qc::read_panel(input),cfg,output);
            std::cout << "Wrote walk-forward artifacts to " << output << '\n';
        } else if (command == "benchmark") {
            int assets = integer("--assets",128), candidates = integer("--candidates",512);
            int scenarios = integer("--scenarios",256), repeats = integer("--repeats",10);
            if (!args.empty()) throw std::runtime_error("unknown option: "+args.begin()->first);
            qc::benchmark(assets,candidates,scenarios,repeats,gpu);
        } else throw std::runtime_error("unknown command: "+command);
        return 0;
    } catch (const std::exception& e) { std::cerr << "error: " << e.what() << '\n'; return 1; }
}
