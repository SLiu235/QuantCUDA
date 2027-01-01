#include "quantcuda/core.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <stdexcept>

namespace qc {
namespace {
using Vector = std::vector<double>;
struct Model {
    std::string name;
    bool credibility = true;
    Scaler scaler;
    Network net;
    std::array<double,features+1> linear{};
    Vector predict(const std::vector<Row>& rows, bool gpu) const {
        std::vector<Feature> x;
        for (const auto& row : rows) x.push_back(scaler.transform(raw_features(row, credibility)));
        Vector result;
        if (name.find("mlp") == 0 && gpu) result = infer_cuda(net, x);
        else {
            for (const auto& row : x) {
                double y = linear[0];
                if (name.find("mlp") == 0) y = infer_one(net, row);
                else for (int j = 0; j < features; ++j) y += linear[j+1]*row[j];
                result.push_back(y);
            }
        }
        for (std::size_t i = 0; i < rows.size(); ++i) result[i] *= rows[i].volatility;
        return result;
    }
};
double gross(const Vector& w) { double v = 0; for (double x : w) v += std::abs(x); return v; }
double turnover(const Vector& w, const Vector& prev) {
    double v = 0;
    for (std::size_t i = 0; i < w.size(); ++i) v += std::abs(w[i]-prev[i]);
    return v;
}
double cost(const Vector& w, const Vector& prev, const std::vector<Row>& day, double impact) {
    double c = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        double trade = std::abs(w[i]-prev[i]);
        c += day[i].half_spread*trade + impact*trade*trade;
    }
    return c;
}
bool feasible(const Vector& w, const Vector& prev, const Config& cfg) {
    if (gross(w) > cfg.gross_cap+1e-10 || turnover(w,prev) > cfg.turnover_cap+1e-10) return false;
    for (double x : w) if (std::abs(x) > cfg.position_cap+1e-10) return false;
    return true;
}
std::vector<Vector> candidates(const Vector& mu, const Vector& prev, const std::vector<Row>& day, const Config& cfg) {
    Vector target(mu.size());
    for (std::size_t a = 0; a < mu.size(); ++a) target[a] = mu[a]/(day[a].volatility*day[a].volatility);
    double center = std::accumulate(target.begin(),target.end(),0.0)/target.size();
    for (auto& x : target) x -= center;
    double norm = gross(target);
    for (auto& x : target) x = norm > 1e-12 ? std::clamp(cfg.gross_cap*x/norm,-cfg.position_cap,cfg.position_cap) : 0;
    std::vector<Vector> result;
    // Holding is offered only if drift has not violated constraints.
    if (feasible(prev,prev,cfg)) result.push_back(prev);
    // Exposure x adjustment grids include cash and partial liquidation candidates.
    for (int exposure = 0; exposure <= 16; ++exposure) {
        for (double blend : {0.25,0.5,1.0}) {
            Vector w(mu.size());
            for (std::size_t a = 0; a < mu.size(); ++a) w[a] = (1-blend)*prev[a]+blend*target[a]*exposure/16.0;
            if (feasible(w,prev,cfg)) result.push_back(w);
        }
    }
    if (result.empty()) throw std::runtime_error("no feasible candidate after drift; risk limits need explicit intervention");
    return result;
}
std::ofstream open_output(const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot create output: "+path);
    out << std::setprecision(17);
    return out;
}
}

void research(const Panel& panel, const Config& cfg, const std::string& output) {
    if (cfg.train < 8 || cfg.calibration < 4 || cfg.refit < 1 || cfg.epochs < 1 ||
        cfg.scenarios < 2 || cfg.scenarios > 1024 || cfg.risk_aversion < 0 ||
        !(cfg.confidence > 0 && cfg.confidence < 1) || cfg.impact < 0 ||
        cfg.position_cap <= 0 || cfg.gross_cap <= 0 || cfg.turnover_cap <= 0)
        throw std::runtime_error("invalid research configuration");
    const int first = cfg.train+cfg.calibration;
    if (static_cast<int>(panel.days.size()) <= first) throw std::runtime_error("not enough sessions for train/calibration/test");
    if (cfg.cuda && !cuda_available()) throw std::runtime_error("CUDA requested but no CUDA device/build is available");
    std::filesystem::create_directories(output);
    auto daily = open_output(output+"/daily.csv");
    auto predictions = open_output(output+"/predictions.csv");
    auto folds = open_output(output+"/folds.csv");
    auto positions = open_output(output+"/positions.csv");
    daily << "decision_ts,model,gross_return,cost,net_return,turnover,gross_exposure,equity,expected_return,predicted_cvar,selected_candidate,candidates\n";
    predictions << "decision_ts,ticker,model,prediction,realized\n";
    folds << "fold,train_start,train_last_label,calibration_start,calibration_last_label,test_start,test_last_decision,model\n";
    positions << "decision_ts,ticker,model,pretrade_weight,target_weight\n";
    const int assets = static_cast<int>(panel.tickers.size());
    const std::vector<std::string> names = {"momentum","ridge","mlp_no_cred","mlp_full"};
    for (const auto& name : names) {
        Vector prev(assets,0);
        double equity = 1;
        for (int begin = first; begin < static_cast<int>(panel.days.size()); begin += cfg.refit) {
            const int cal_begin = begin-cfg.calibration, train_begin = cal_begin-cfg.train;
            const int end = std::min(begin+cfg.refit,static_cast<int>(panel.days.size()));
            if (panel.days[cal_begin-1][0].label_end_ts > panel.days[cal_begin][0].decision_ts ||
                panel.days[begin-1][0].label_end_ts > panel.days[begin][0].decision_ts)
                throw std::runtime_error("unavailable labels at fold boundary");
            Model model; model.name = name; model.credibility = name != "mlp_no_cred";
            std::vector<Feature> x;
            Vector y;
            for (int d = train_begin; d < cal_begin; ++d) for (const auto& row : panel.days[d]) {
                x.push_back(raw_features(row,model.credibility)); y.push_back(row.forward_return/row.volatility);
            }
            model.scaler.fit(x);
            for (auto& row : x) row = model.scaler.transform(row);
            if (name.find("mlp") == 0) model.net = fit_network(x,y,cfg.seed,cfg.epochs);
            else {
                if (name == "momentum") for (auto& row : x) for (int j = 1; j < features; ++j) row[j] = 0;
                model.linear = fit_ridge(x,y);
            }
            folds << begin << ',' << panel.days[train_begin][0].decision_ts << ','
                  << panel.days[cal_begin-1][0].label_end_ts << ',' << panel.days[cal_begin][0].decision_ts << ','
                  << panel.days[begin-1][0].label_end_ts << ',' << panel.days[begin][0].decision_ts << ','
                  << panel.days[end-1][0].decision_ts << ',' << name << '\n';
            // Held-out calibration errors; never training residuals. Joint day
            // resampling preserves contemporaneous cross-asset dependence.
            Vector residuals(assets*cfg.calibration), residual_mean(assets,0);
            for (int d = cal_begin; d < begin; ++d) {
                auto pred = model.predict(panel.days[d],cfg.cuda);
                for (int a = 0; a < assets; ++a) {
                    double residual = (panel.days[d][a].forward_return-pred[a])/panel.days[d][a].volatility;
                    residuals[a*cfg.calibration+d-cal_begin] = residual;
                    residual_mean[a] += residual/cfg.calibration;
                }
            }
            std::mt19937_64 rng(cfg.seed+begin);
            std::uniform_int_distribution<int> sample(0,cfg.calibration-1);
            std::vector<int> indices(cfg.scenarios);
            for (auto& i : indices) i = sample(rng);
            for (int d = begin; d < end; ++d) {
                const auto& day = panel.days[d];
                auto mu = model.predict(day,cfg.cuda);
                auto choices = candidates(mu,prev,day,cfg);
                RiskBatch batch;
                batch.assets = assets; batch.scenarios = cfg.scenarios;
                batch.candidates = static_cast<int>(choices.size()); batch.confidence = cfg.confidence;
                batch.returns.resize(assets*cfg.scenarios);
                for (int a = 0; a < assets; ++a) for (int s = 0; s < cfg.scenarios; ++s)
                    batch.returns[a*cfg.scenarios+s] = mu[a]+day[a].volatility*(residuals[a*cfg.calibration+indices[s]]-residual_mean[a]);
                for (const auto& w : choices) {
                    batch.weights.insert(batch.weights.end(),w.begin(),w.end());
                    batch.costs.push_back(cost(w,prev,day,cfg.impact));
                }
                const auto risks = cfg.cuda ? risk_cuda(batch) : risk_cpu(batch);
                int best = 0;
                const auto score = [&](int p) { return risks[p].mean-cfg.risk_aversion*std::max(0.0,risks[p].cvar); };
                for (int p = 1; p < batch.candidates; ++p) if (score(p) > score(best)+1e-12) best = p;
                const auto& w = choices[best];
                double realized = 0;
                for (int a = 0; a < assets; ++a) {
                    realized += w[a]*day[a].forward_return;
                    predictions << day[a].decision_ts << ',' << day[a].ticker << ',' << name << ',' << mu[a] << ',' << day[a].forward_return << '\n';
                    positions << day[a].decision_ts << ',' << day[a].ticker << ',' << name << ',' << prev[a] << ',' << w[a] << '\n';
                }
                const double net = realized-batch.costs[best];
                if (!std::isfinite(net) || net <= -1) throw std::runtime_error("portfolio insolvency/nonfinite P&L");
                equity *= 1+net;
                daily << day[0].decision_ts << ',' << name << ',' << realized << ',' << batch.costs[best] << ','
                      << net << ',' << turnover(w,prev) << ',' << gross(w) << ',' << equity << ','
                      << risks[best].mean << ',' << risks[best].cvar << ',' << best << ',' << choices.size() << '\n';
                for (int a = 0; a < assets; ++a) prev[a] = w[a]*(1+day[a].forward_return)/(1+net);
            }
        }
    }
    if (!daily || !folds || !predictions || !positions) throw std::runtime_error("output write failed");
}
} // namespace qc
