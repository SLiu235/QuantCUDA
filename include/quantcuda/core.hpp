#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace qc {
constexpr int features = 5;
constexpr int hidden = 16;
using Feature = std::array<double, features>;

struct Row {
    std::int64_t decision_ts{}, available_ts{}, label_end_ts{};
    std::string ticker;
    double momentum{}, sentiment{}, credibility{}, volatility{}, forward_return{}, half_spread{};
};
struct Panel {
    std::vector<std::vector<Row>> days;
    std::vector<std::string> tickers;
};
Panel read_panel(const std::string& path);
Feature raw_features(const Row& row, bool credibility);

struct Scaler {
    Feature mean{}, scale{};
    void fit(const std::vector<Feature>& x);
    Feature transform(const Feature& x) const;
};

// Flat, POD parameter layout shared by the CPU reference and device inference.
struct Network {
    double w1[hidden * features]{};
    double b1[hidden]{};
    double w2[hidden]{};
    double b2{};
};
double infer_one(const Network& net, const Feature& x);
Network fit_network(const std::vector<Feature>& x, const std::vector<double>& y,
                    std::uint64_t seed, int epochs = 80);
std::array<double, features + 1> fit_ridge(const std::vector<Feature>& x,
                                        const std::vector<double>& y, double penalty = 10.0);

struct RiskBatch {
    int assets{}, scenarios{}, candidates{};
    // SoA: neighboring scenario threads read neighboring addresses.
    std::vector<double> returns; // [asset * scenarios + scenario]
    std::vector<double> weights; // [candidate * assets + asset]
    std::vector<double> costs;   // one known, scenario-independent cost per candidate
    double confidence = 0.95;
};
struct RiskResult { double mean{}, cvar{}; };
void validate(const RiskBatch& batch);
RiskResult summarize(std::vector<double> pnl, double confidence);
std::vector<RiskResult> risk_cpu(const RiskBatch& batch);

struct GpuTiming { double kernel_ms{}, total_ms{}; std::string device; };
bool cuda_available();
std::vector<double> infer_cuda(const Network&, const std::vector<Feature>&);
std::vector<RiskResult> risk_cuda(const RiskBatch&, GpuTiming* timing = nullptr);

struct Config {
    int train = 128, calibration = 32, refit = 32, scenarios = 256, epochs = 80;
    std::uint64_t seed = 42;
    double risk_aversion = 0.15, confidence = 0.95, impact = 0.001;
    double position_cap = 0.15, gross_cap = 1.0, turnover_cap = 0.5;
    bool cuda = false;
};
void research(const Panel&, const Config&, const std::string& output);
void benchmark(int assets, int candidates, int scenarios, int repeats, bool gpu);
} // namespace qc
