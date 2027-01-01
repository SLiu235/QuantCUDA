#include "quantcuda/core.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
int checks = 0;
void require(bool ok, const char* message) { ++checks; if (!ok) throw std::runtime_error(message); }
void near(double x, double y, double tol = 1e-10) { require(std::abs(x-y) <= tol*(1+std::abs(y)),"numerical mismatch"); }
template<class F> void rejects(F f) { bool rejected = false; try { f(); } catch (const std::exception&) { rejected = true; } require(rejected,"invalid input accepted"); }
}
int main(int argc, char** argv) {
    try {
        bool gpu = argc > 1 && std::string(argv[1]) == "--cuda";
        if (gpu) require(qc::cuda_available(),"GPU tests requested but device unavailable");
        auto tail = qc::summarize({-4,-2,1,5},0.625); // tail mass 1.5
        near(tail.mean,0); near(tail.cvar,10.0/3);
        near(qc::summarize({1,1,1},0.95).cvar,-1); // risk may be negative
        near(qc::summarize({-4,-2,1,5},0.99).cvar,4);
        rejects([]{ qc::summarize({},0.95); });
        rejects([]{ qc::summarize({std::numeric_limits<double>::quiet_NaN()},0.95); });
        std::mt19937_64 rng(7); std::normal_distribution<double> normal(0,0.03);
        for (int scenarios : {2,3,31,128,257,1024}) {
            qc::RiskBatch b; b.assets = 7; b.candidates = 5; b.scenarios = scenarios;
            b.returns.resize(b.assets*scenarios); b.weights.resize(b.assets*b.candidates); b.costs.resize(b.candidates,0.001);
            for (auto& x : b.returns) x = normal(rng);
            for (auto& x : b.weights) x = normal(rng);
            for (double confidence : {1e-20,0.01,0.625,0.95,0.999}) {
                b.confidence = confidence;
                auto cpu = qc::risk_cpu(b);
                auto expensive = b;
                for (auto& c : expensive.costs) c += 0.002;
                auto shifted = qc::risk_cpu(expensive);
                for (int p = 0; p < b.candidates; ++p) {
                    near(shifted[p].mean,cpu[p].mean-0.002);
                    near(shifted[p].cvar,cpu[p].cvar+0.002);
                }
                if (gpu) {
                    auto device = qc::risk_cuda(b);
                    for (int p = 0; p < b.candidates; ++p) { near(device[p].mean,cpu[p].mean); near(device[p].cvar,cpu[p].cvar); }
                }
            }
            b.weights.clear(); rejects([&]{ qc::risk_cpu(b); });
        }
        qc::Scaler scaler;
        std::vector<qc::Feature> x; std::vector<double> y;
        for (int i = 0; i < 128; ++i) {
            double v = (i-64)/32.0;
            x.push_back({v,std::sin(v),0,1,0}); y.push_back(0.4*v-0.2*std::sin(v));
        }
        scaler.fit(x); near(scaler.transform(x.front())[3],0);
        auto net = qc::fit_network(x,y,42,150);
        double loss = 0, null_loss = 0;
        for (int i = 0; i < 101; ++i) {
            double v = -1.9+i*0.038;
            qc::Feature row{v,std::sin(v),0,1,0};
            double target = 0.4*v-0.2*std::sin(v), err = qc::infer_one(net,row)-target;
            loss += err*err; null_loss += target*target;
        }
        require(loss < null_loss*0.3,"network failed to learn smooth regression");
        auto ridge = qc::fit_ridge(x,y,0.001); near(ridge[1],0.4,0.001);
        if (gpu) for (int count : {1,127,257}) {
            std::vector<qc::Feature> batch(count);
            for (auto& row : batch) for (auto& v : row) v = normal(rng);
            auto got = qc::infer_cuda(net,batch);
            for (int i = 0; i < count; ++i) near(got[i],qc::infer_one(net,batch[i]));
        }
        qc::Row row; row.momentum=1; row.sentiment=0.4; row.volatility=0.01; row.credibility=0.1;
        auto off = qc::raw_features(row,false), on = qc::raw_features(row,true);
        row.credibility=0.9;
        require(off == qc::raw_features(row,false),"credibility leaked into ablation");
        require(on != qc::raw_features(row,true),"credibility feature absent");
        std::cout << checks << " checks passed (" << (gpu ? "CPU + CUDA" : "CPU; CUDA not exercised") << ")\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
