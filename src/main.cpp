#include "benchmark.hpp"
#include "dataset.hpp"
#include "ivf_index.hpp"
#include "metrics.hpp"
#include <CLI/CLI.hpp>
#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::int64_t elapsed_us(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

std::int64_t elapsed_ms(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

std::expected<std::vector<float>, std::string> parse_vector(std::string s) {
    std::ranges::replace(s, ',', ' ');
    std::istringstream iss(s);
    std::vector<float> vec;
    float v = 0.0f;
    while (iss >> v) {
        vec.push_back(v);
    }
    if (vec.empty()) {
        return std::unexpected("Failed to parse query vector");
    }
    return vec;
}

void print_benchmark(
    const vs::IndexHeader &hdr, std::int64_t open_us, const vs::BenchmarkReport &rep) {
    std::cout << std::format("Index: {} vectors, dim={}, clusters={} (mmap: {} us)\n",
        hdr.num_vectors, hdr.dim, hdr.num_clusters, open_us);
    std::cout << std::format("Benchmark: {} queries, top-k={}\n\n", rep.num_queries, rep.top_k);
    std::cout << std::format("{:<16}{:>10}{:>10}{:>12}\n", "method", "avg_us", "speedup",
        std::format("recall@{}", rep.top_k));
    std::cout << std::format(
        "{:<16}{:>10.1f}{:>9.2f}x{:>11.1f}%\n", "brute-force", rep.brute_force_avg_us, 1.0, 100.0);

    for (const auto &run : rep.ivf_runs) {
        std::string label = std::format("ivf (p={})", run.nprobe);
        std::cout << std::format(
            "{:<16}{:>10.1f}{:>9.2f}x{:>11.1f}%\n", label, run.avg_us, run.speedup, run.recall);
    }
}

int cmd_query(const std::string &index_path, const std::string &vec_str, std::uint32_t top_k,
    std::uint32_t nprobe, const std::string &metric) {
    auto q_vec = parse_vector(vec_str);
    if (!q_vec) {
        std::cerr << "Error: " << q_vec.error() << "\n";
        return 1;
    }

    auto t_open = Clock::now();
    auto idx_res = vs::MappedIvfIndex::open(index_path);
    auto open_us = elapsed_us(t_open);
    if (!idx_res) {
        std::cerr << "Open error: " << idx_res.error() << "\n";
        return 1;
    }

    auto t_search = Clock::now();
    std::expected<std::vector<vs::SearchResult>, std::string> search_res;
    if (metric == "l2") {
        search_res = idx_res->search(*q_vec, top_k, nprobe, vs::L2Metric{});
    } else if (metric == "cosine") {
        search_res = idx_res->search(*q_vec, top_k, nprobe, vs::CosineMetric{});
    } else {
        search_res = idx_res->search_auto(*q_vec, top_k, nprobe);
    }
    auto search_us = elapsed_us(t_search);

    if (!search_res) {
        std::cerr << "Search error: " << search_res.error() << "\n";
        return 1;
    }

    std::cout << std::format(
        "Top-{} (mmap: {} us, search: {} us):\n", search_res->size(), open_us, search_us);
    for (std::size_t i = 0; i < search_res->size(); ++i) {
        std::cout << std::format(
            "  #{}  id={}  dist={}\n", i + 1, (*search_res)[i].id, (*search_res)[i].distance);
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    CLI::App app{"vsearch - in-memory ANN vector search (IVF + Boost.Interprocess)"};
    app.require_subcommand(1);

    auto *gen_cmd = app.add_subcommand("generate", "Generate synthetic vectors to a CSV file");
    std::string gen_out = "data.csv";
    std::uint32_t gen_count = 1000;
    std::uint32_t gen_dim = 8;
    std::uint32_t gen_clusters = 10;
    gen_cmd->add_option("-o,--output", gen_out, "Output CSV path")->required();
    gen_cmd->add_option("-n,--count", gen_count, "Number of vectors (default: 1000)");
    gen_cmd->add_option("-d,--dim", gen_dim, "Vector dimension (default: 8)");
    gen_cmd->add_option("-c,--clusters", gen_clusters, "Number of clusters (default: 10)");

    auto *build_cmd = app.add_subcommand("build", "Build IVF index from CSV and save to disk");
    std::string build_in;
    std::string build_out;
    std::uint32_t build_clusters = 16;
    std::uint32_t build_iters = 25;
    std::string build_metric = "l2";
    build_cmd->add_option("-i,--input", build_in, "Input CSV file")->required();
    build_cmd->add_option("-o,--output", build_out, "Output binary index file")->required();
    build_cmd->add_option(
        "-c,--clusters", build_clusters, "Number of k-means clusters (default: 16)");
    build_cmd->add_option("--iters", build_iters, "Max k-means iterations (default: 25)");
    build_cmd
        ->add_option("-m,--metric", build_metric, "Distance metric: l2 or cosine (default: l2)")
        ->check(CLI::IsMember({"l2", "cosine"}));

    auto *query_cmd =
        app.add_subcommand("query", "Search Top-K nearest vectors using memory-mapped index");
    std::string query_idx;
    std::string query_vec_str;
    std::uint32_t query_k = 5;
    std::uint32_t query_nprobe = 3;
    std::string query_metric = "auto";
    query_cmd->add_option("-i,--index", query_idx, "Index file path")->required();
    query_cmd->add_option("-q,--vector", query_vec_str, "Query vector, e.g. \"1.0,2.5,-0.5\"")
        ->required();
    query_cmd->add_option("-k,--top-k", query_k, "Number of neighbors to return (default: 5)");
    query_cmd->add_option("-p,--nprobe", query_nprobe, "Clusters to probe (default: 3)");
    query_cmd->add_option("-m,--metric", query_metric, "Metric: auto, l2 or cosine (default: auto)")
        ->check(CLI::IsMember({"auto", "l2", "cosine"}));

    auto *bench_cmd =
        app.add_subcommand("benchmark", "Compare IVF search vs brute-force (speedup and Recall@K)");
    std::string bench_idx;
    std::uint32_t bench_queries = 100;
    std::uint32_t bench_k = 10;
    std::uint32_t bench_seed = 123;
    std::vector<std::uint32_t> bench_nprobes = {1, 2, 4, 8};
    bench_cmd->add_option("-i,--index", bench_idx, "Index file path")->required();
    bench_cmd->add_option("-n,--queries", bench_queries, "Number of queries (default: 100)");
    bench_cmd->add_option("-k,--top-k", bench_k, "Top-K neighbors (default: 10)");
    bench_cmd->add_option(
        "-p,--nprobes", bench_nprobes, "nprobe values to test (default: 1 2 4 8)");
    bench_cmd->add_option("--seed", bench_seed, "Random seed for query sampling (default: 123)");

    CLI11_PARSE(app, argc, argv);

    if (*gen_cmd) {
        auto ds = vs::generate_synthetic(gen_count, gen_dim, gen_clusters);
        if (auto res = vs::save_csv(gen_out, ds); !res) {
            std::cerr << "Error: " << res.error() << "\n";
            return 1;
        }
        std::cout << std::format(
            "Generated {} vectors (dim={}) -> {}\n", ds.count, ds.dim, gen_out);
    } else if (*build_cmd) {
        auto t0 = Clock::now();
        auto ds_res = vs::load_csv(build_in);
        if (!ds_res) {
            std::cerr << "CSV error: " << ds_res.error() << "\n";
            return 1;
        }

        vs::MetricType mt =
            (build_metric == "cosine") ? vs::MetricType::Cosine : vs::MetricType::L2;
        if (auto res = vs::build_ivf_index(*ds_res, build_out, build_clusters, mt, build_iters);
            !res) {
            std::cerr << "Build error: " << res.error() << "\n";
            return 1;
        }
        auto ms = elapsed_ms(t0);

        std::cout << std::format("Index built: {}\n", build_out);
        std::cout << std::format("  vectors:  {} (dim: {})\n", ds_res->count, ds_res->dim);
        std::cout << std::format("  clusters: {}\n", std::min(build_clusters, ds_res->count));
        std::cout << std::format("  metric:   {}\n", build_metric);
        std::cout << std::format("  time:     {} ms\n", ms);
    } else if (*query_cmd) {
        return cmd_query(query_idx, query_vec_str, query_k, query_nprobe, query_metric);
    } else if (*bench_cmd) {
        auto t_open = Clock::now();
        auto idx_res = vs::MappedIvfIndex::open(bench_idx);
        auto open_us = elapsed_us(t_open);
        if (!idx_res) {
            std::cerr << "Open error: " << idx_res.error() << "\n";
            return 1;
        }

        auto rep = vs::run_benchmark(*idx_res, bench_queries, bench_k, bench_nprobes, bench_seed);
        if (!rep) {
            std::cerr << "Benchmark error: " << rep.error() << "\n";
            return 1;
        }
        print_benchmark(idx_res->header(), open_us, *rep);
    }

    return 0;
}
