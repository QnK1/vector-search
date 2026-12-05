#pragma once

#include "ivf_index.hpp"
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace vs {

struct ProbeStats {
    std::uint32_t nprobe = 0;
    double avg_us = 0.0;
    double speedup = 0.0;
    double recall = 0.0;
};

struct BenchmarkReport {
    std::uint32_t num_queries = 0;
    std::uint32_t top_k = 0;
    double brute_force_avg_us = 0.0;
    std::vector<ProbeStats> ivf_runs;
};

std::expected<BenchmarkReport, std::string>
run_benchmark(const MappedIvfIndex &index, std::uint32_t num_queries, std::uint32_t top_k,
              const std::vector<std::uint32_t> &nprobes, std::uint32_t seed = 123);

} // namespace vs
