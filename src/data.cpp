#include "quantcuda/core.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace qc {
namespace {
std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> result;
    std::stringstream stream(line);
    std::string item;
    while (std::getline(stream, item, ',')) result.push_back(item);
    return result;
}
double number(const std::string& s) {
    std::size_t used = 0;
    const double x = std::stod(s, &used);
    if (used != s.size() || !std::isfinite(x)) throw std::runtime_error("invalid finite number: " + s);
    return x;
}
std::int64_t timestamp(const std::string& s) {
    std::size_t used = 0;
    auto t = std::stoll(s, &used);
    if (used != s.size() || t < 0) throw std::runtime_error("invalid timestamp: " + s);
    return t;
}
}

Panel read_panel(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open panel: " + path);
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "decision_ts,feature_available_ts,label_end_ts,ticker,momentum,sentiment,credibility,volatility,forward_return,half_spread")
        throw std::runtime_error("unexpected CSV header; see docs/DATA_CONTRACT.md");
    std::map<std::int64_t, std::map<std::string, Row>> grouped;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto c = split(line);
        if (c.size() != 10) throw std::runtime_error("expected 10 CSV fields");
        Row row{timestamp(c[0]), timestamp(c[1]), timestamp(c[2]), c[3],
                number(c[4]), number(c[5]), number(c[6]), number(c[7]), number(c[8]), number(c[9])};
        if (row.ticker.empty() || row.available_ts > row.decision_ts || row.label_end_ts <= row.decision_ts)
            throw std::runtime_error("invalid ticker or point-in-time boundary");
        if (row.volatility <= 0 || row.credibility < 0 || row.credibility > 1 ||
            row.half_spread < 0 || row.forward_return < -1.0)
            throw std::runtime_error("invalid volatility, credibility, cost or asset return");
        if (!grouped[row.decision_ts].emplace(row.ticker, row).second)
            throw std::runtime_error("duplicate decision/ticker");
    }
    Panel panel;
    for (const auto& [time, stocks] : grouped) {
        (void)time;
        std::vector<std::string> tickers;
        std::vector<Row> day;
        for (const auto& [ticker, row] : stocks) { tickers.push_back(ticker); day.push_back(row); }
        if (panel.days.empty()) panel.tickers = tickers;
        if (tickers != panel.tickers) throw std::runtime_error("panel must have a stable rectangular universe");
        for (const auto& row : day)
            if (row.label_end_ts != day.front().label_end_ts)
                throw std::runtime_error("asset label horizons must match within a decision");
        if (!panel.days.empty() && panel.days.back().front().label_end_ts > day.front().decision_ts)
            throw std::runtime_error("overlapping labels: this engine supports one-period realized P&L only");
        panel.days.push_back(day);
    }
    if (panel.tickers.size() < 2 || panel.days.empty()) throw std::runtime_error("need at least two assets");
    return panel;
}

Feature raw_features(const Row& r, bool credibility) {
    // Gate sentiment explicitly; the ablation removes BOTH credibility channels.
    return {r.momentum, r.sentiment, credibility ? r.sentiment * r.credibility : r.sentiment,
            credibility ? r.credibility : 0.0, std::log(r.volatility)};
}
void Scaler::fit(const std::vector<Feature>& x) {
    if (x.empty()) throw std::runtime_error("empty scaler fit");
    mean.fill(0); scale.fill(0);
    for (const auto& row : x) for (int j = 0; j < features; ++j) mean[j] += row[j] / x.size();
    for (const auto& row : x) for (int j = 0; j < features; ++j) scale[j] += (row[j]-mean[j])*(row[j]-mean[j])/x.size();
    for (auto& v : scale) v = std::max(std::sqrt(v), 1e-8);
}
Feature Scaler::transform(const Feature& x) const {
    Feature out{};
    for (int j = 0; j < features; ++j) out[j] = std::clamp((x[j]-mean[j])/scale[j], -8.0, 8.0);
    return out;
}
} // namespace qc
