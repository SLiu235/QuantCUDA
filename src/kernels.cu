#include "quantcuda/core.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>

#include <chrono>
#include <cmath>
#include <stdexcept>

namespace qc {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> class DeviceBuffer {
public:
    T* ptr = nullptr;
    explicit DeviceBuffer(std::size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&ptr), n*sizeof(T))); }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void upload(const T* data, std::size_t n) { check(cudaMemcpy(ptr, data, n*sizeof(T), cudaMemcpyHostToDevice)); }
    void download(T* data, std::size_t n) { check(cudaMemcpy(data, ptr, n*sizeof(T), cudaMemcpyDeviceToHost)); }
};
class Event {
public:
    cudaEvent_t event{};
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

__global__ void inference_kernel(Network net, const double* x, double* out, int rows) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    double prediction = net.b2;
    for (int h = 0; h < hidden; ++h) {
        double z = net.b1[h];
        #pragma unroll
        for (int j = 0; j < features; ++j) z += net.w1[h*features+j]*x[j*rows+i];
        prediction += net.w2[h]*tanh(z);
    }
    out[i] = prediction;
}

// One block per portfolio. A thread owns scenarios, all threads traverse assets
// together: coalesced SoA reads, no global P&L tensor, no floating-point atomics.
// Bitonic sort computes the empirical fractional tail exactly (FP64 arithmetic).
__global__ void risk_kernel(const double* returns, const double* weights, const double* costs,
                            RiskResult* out, int assets, int scenarios, int padded, double confidence) {
    extern __shared__ double memory[];
    double* pnl = memory;
    double* sums = memory + padded;
    const int p = blockIdx.x, tid = threadIdx.x;
    double total = 0.0;
    for (int s = tid; s < padded; s += blockDim.x) {
        double value = CUDART_INF;
        if (s < scenarios) {
            value = -costs[p];
            for (int a = 0; a < assets; ++a) value += weights[p*assets+a]*returns[a*scenarios+s];
            total += value;
        }
        pnl[s] = value;
    }
    sums[tid] = total;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid+stride];
        __syncthreads();
    }
    for (int width = 2; width <= padded; width <<= 1) {
        for (int stride = width/2; stride > 0; stride >>= 1) {
            for (int i = tid; i < padded; i += blockDim.x) {
                int other = i ^ stride;
                if (other > i) {
                    bool ascending = (i & width) == 0;
                    double left = pnl[i], right = pnl[other];
                    if ((ascending && left > right) || (!ascending && left < right)) {
                        pnl[i] = right; pnl[other] = left;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        double mass = (1.0-confidence)*scenarios;
        int whole = static_cast<int>(floor(mass));
        double tail = 0.0;
        for (int s = 0; s < whole; ++s) tail -= pnl[s];
        if (whole < scenarios) tail -= (mass-whole)*pnl[whole];
        out[p] = {sums[0]/scenarios, tail/mass};
    }
}
} // namespace

bool cuda_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
std::vector<double> infer_cuda(const Network& net, const std::vector<Feature>& x) {
    if (x.empty()) return {};
    const int n = static_cast<int>(x.size());
    std::vector<double> soa(x.size()*features), out(x.size());
    for (int j = 0; j < features; ++j) for (int i = 0; i < n; ++i) soa[j*n+i] = x[i][j];
    DeviceBuffer<double> input(soa.size()), output(out.size());
    input.upload(soa.data(), soa.size());
    inference_kernel<<<(n+127)/128,128>>>(net, input.ptr, output.ptr, n);
    check(cudaGetLastError());
    output.download(out.data(), out.size());
    return out;
}
std::vector<RiskResult> risk_cuda(const RiskBatch& b, GpuTiming* timing) {
    auto start = std::chrono::steady_clock::now();
    validate(b);
    std::vector<RiskResult> out(b.candidates);
    double kernel_ms = 0;
    {
        DeviceBuffer<double> returns(b.returns.size()), weights(b.weights.size()), costs(b.costs.size());
        DeviceBuffer<RiskResult> result(out.size());
        returns.upload(b.returns.data(), b.returns.size());
        weights.upload(b.weights.data(), b.weights.size());
        costs.upload(b.costs.data(), b.costs.size());
        int padded = 1;
        while (padded < b.scenarios) padded <<= 1;
        Event begin, end;
        check(cudaEventRecord(begin.event));
        risk_kernel<<<b.candidates,128,(padded+128)*sizeof(double)>>>(
            returns.ptr, weights.ptr, costs.ptr, result.ptr, b.assets, b.scenarios, padded, b.confidence);
        check(cudaGetLastError());
        check(cudaEventRecord(end.event));
        check(cudaEventSynchronize(end.event));
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, begin.event, end.event));
        kernel_ms = elapsed;
        result.download(out.data(), out.size());
    }
    if (timing) {
        timing->total_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        timing->kernel_ms = kernel_ms;
        int device = 0; cudaDeviceProp properties{};
        check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&properties, device));
        timing->device = properties.name;
    }
    return out;
}
} // namespace qc
