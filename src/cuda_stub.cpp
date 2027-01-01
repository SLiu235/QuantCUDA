#include "quantcuda/core.hpp"
#include <stdexcept>
namespace qc {
bool cuda_available() { return false; }
std::vector<double> infer_cuda(const Network&, const std::vector<Feature>&) {
    throw std::runtime_error("CUDA unavailable: rebuild with CUDA=1 or QUANTCUDA_ENABLE_CUDA=ON");
}
std::vector<RiskResult> risk_cuda(const RiskBatch&, GpuTiming*) {
    throw std::runtime_error("CUDA unavailable: rebuild with CUDA=1 or QUANTCUDA_ENABLE_CUDA=ON");
}
}
