#include "quantcuda/core.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace qc {
void validate(const RiskBatch& b) {
    if (b.assets < 1 || b.scenarios < 2 || b.scenarios > 1024 || b.candidates < 1 ||
        !(b.confidence > 0 && b.confidence < 1) ||
        b.returns.size() != static_cast<std::size_t>(b.assets)*b.scenarios ||
        b.weights.size() != static_cast<std::size_t>(b.assets)*b.candidates ||
        b.costs.size() != static_cast<std::size_t>(b.candidates))
        throw std::runtime_error("invalid risk batch (2..1024 scenarios supported)");
    for (const auto* v : {&b.returns, &b.weights, &b.costs})
        for (const auto x : *v) if (!std::isfinite(x)) throw std::runtime_error("nonfinite risk input");
    for (double c : b.costs) if (c < 0) throw std::runtime_error("negative transaction cost");
}
RiskResult summarize(std::vector<double> pnl, double confidence) {
    if (pnl.empty() || !(confidence > 0 && confidence < 1)) throw std::runtime_error("invalid tail inputs");
    for (double v : pnl) if (!std::isfinite(v)) throw std::runtime_error("nonfinite P&L");
    const double mean = std::accumulate(pnl.begin(), pnl.end(), 0.0)/pnl.size();
    std::sort(pnl.begin(), pnl.end()); // Worst P&L first; loss = -P&L.
    const double mass = (1-confidence)*pnl.size();
    const int whole = static_cast<int>(std::floor(mass));
    double tail = 0;
    for (int i = 0; i < whole; ++i) tail -= pnl[i];
    if (whole < static_cast<int>(pnl.size())) tail -= (mass-whole)*pnl[whole];
    return {mean, tail/mass};
}
std::vector<RiskResult> risk_cpu(const RiskBatch& b) {
    validate(b);
    std::vector<RiskResult> result(b.candidates);
    std::vector<double> pnl(b.scenarios);
    for (int p = 0; p < b.candidates; ++p) {
        std::fill(pnl.begin(), pnl.end(), -b.costs[p]);
        for (int a = 0; a < b.assets; ++a)
            for (int s = 0; s < b.scenarios; ++s)
                pnl[s] += b.weights[p*b.assets+a] * b.returns[a*b.scenarios+s];
        result[p] = summarize(pnl, b.confidence);
    }
    return result;
}
} // namespace qc
