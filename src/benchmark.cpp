#include "benchmark.hpp"
#include <algorithm>
#include <chrono>
#include <random>
#include <unordered_set>

namespace vs {

namespace {

std::vector<std::vector<float>> sample_queries(const MappedIvfIndex &index, std::uint32_t count,
                                               std::uint32_t seed) {
    const auto &hdr = index.header();
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::uint32_t> idx_dist(0, hdr.num_vectors - 1);
    std::normal_distribution<float> noise(0.0f, 1.0f);

    std::vector<std::vector<float>> queries(count, std::vector<float>(hdr.dim));
    for (auto &q : queries) {
        auto base = index.raw_vector(idx_dist(rng));
        for (std::uint32_t d = 0; d < hdr.dim; ++d) {
            q[d] = base[d] + noise(rng);
        }
    }
    return queries;
}

std::size_t count_hits(const std::vector<SearchResult> &res,
                       const std::unordered_set<std::uint32_t> &truth) {
    return static_cast<std::size_t>(std::ranges::count_if(
        res, [&truth](const SearchResult &item) { return truth.contains(item.id); }));
}

} // namespace

std::expected<BenchmarkReport, std::string>
run_benchmark(const MappedIvfIndex &index, std::uint32_t num_queries, std::uint32_t top_k,
              const std::vector<std::uint32_t> &nprobes, std::uint32_t seed) {
    const auto &hdr = index.header();
    if (hdr.num_vectors == 0 || num_queries == 0) {
        return std::unexpected("Empty index or zero queries");
    }

    auto queries = sample_queries(index, num_queries, seed);

    // Exact brute-force baseline
    std::vector<std::unordered_set<std::uint32_t>> truth(num_queries);
    auto t_bf0 = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0; i < num_queries; ++i) {
        auto res = index.search_exact_auto(queries[i], top_k);
        if (!res) {
            return std::unexpected(res.error());
        }
        for (const auto &item : *res) {
            truth[i].insert(item.id);
        }
    }
    auto t_bf1 = std::chrono::steady_clock::now();

    BenchmarkReport report{};
    report.num_queries = num_queries;
    report.top_k = top_k;
    report.brute_force_avg_us =
        static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_bf1 - t_bf0).count()) /
        static_cast<double>(num_queries);

    for (std::uint32_t nprobe : nprobes) {
        if (nprobe == 0 || nprobe > hdr.num_clusters) {
            continue;
        }

        std::size_t hits = 0;
        std::size_t total = 0;
        auto t_ivf0 = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < num_queries; ++i) {
            auto res = index.search_auto(queries[i], top_k, nprobe);
            if (!res) {
                return std::unexpected(res.error());
            }
            hits += count_hits(*res, truth[i]);
            total += truth[i].size();
        }
        auto t_ivf1 = std::chrono::steady_clock::now();

        double ivf_avg_us =
            static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_ivf1 - t_ivf0).count()) /
            static_cast<double>(num_queries);
        double speedup = (ivf_avg_us > 0.0) ? (report.brute_force_avg_us / ivf_avg_us) : 0.0;
        double recall =
            (total > 0) ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;

        report.ivf_runs.push_back(
            {.nprobe = nprobe, .avg_us = ivf_avg_us, .speedup = speedup, .recall = recall});
    }

    return report;
}

} // namespace vs
