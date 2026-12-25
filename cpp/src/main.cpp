#include "algorithms.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace ugo;

static int find_landmark_node(const Graph& g, const std::string& label_substr) {
    for (const auto& nd : g.nodes) {
        if (nd.label.find(label_substr) != std::string::npos) return nd.id;
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string out_dir = "results";
    int k_target = 8;
    int max_k = 15;
    int bench_dijkstra_runs = 200;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--k" && i + 1 < argc) k_target = std::stoi(argv[++i]);
        else if (arg == "--max-k" && i + 1 < argc) max_k = std::stoi(argv[++i]);
        else if (arg == "--bench-runs" && i + 1 < argc) bench_dijkstra_runs = std::stoi(argv[++i]);
    }

    std::filesystem::create_directories(out_dir);

    auto t_start = std::chrono::high_resolution_clock::now();
    Graph g = build_hanoi_graph(52, 52, 2026);
    std::cout << "[C++17] Built Hanoi Urban Graph: " << g.num_nodes()
              << " intersections, " << g.num_edges() << " directed road segments\n";

    // 1. Save graph nodes & edges for Python plotting & Python benchmark
    {
        std::ofstream out(out_dir + "/nodes.csv");
        out << "id,lat,lon,population,zone,label\n" << std::fixed << std::setprecision(6);
        for (const auto& nd : g.nodes) {
            out << nd.id << "," << nd.lat << "," << nd.lon << ","
                << nd.population << "," << nd.zone << "," << nd.label << "\n";
        }
    }
    {
        std::ofstream out(out_dir + "/edges.csv");
        out << "u,v,dist_km,speed_kmh,congestion,road_class\n" << std::fixed << std::setprecision(5);
        for (int u = 0; u < g.num_nodes(); ++u) {
            for (const auto& e : g.adj[u]) {
                out << u << "," << e.to << "," << e.dist_km << ","
                    << e.speed_kmh << "," << e.congestion << "," << e.road_class << "\n";
            }
        }
    }

    // 2. Isochrone maps from Ho Guom (Off-Peak vs Rush-Hour)
    int ho_guom = find_landmark_node(g, "Ho Guom");
    auto iso_offpeak = single_source_dijkstra(g, ho_guom, false);
    auto iso_rush = single_source_dijkstra(g, ho_guom, true);
    {
        std::ofstream out(out_dir + "/isochrones.csv");
        out << "id,time_offpeak_min,time_rush_min\n" << std::fixed << std::setprecision(4);
        for (int i = 0; i < g.num_nodes(); ++i) {
            out << i << "," << iso_offpeak[i] << "," << iso_rush[i] << "\n";
        }
    }

    // 3. Precompute candidate distance matrix (Rush-Hour) for p-Median optimization
    auto candidates = build_candidate_pool(g, 160);
    auto t_dijk0 = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<double>> dist_matrix;
    dist_matrix.reserve(candidates.size());
    for (int c : candidates) {
        dist_matrix.push_back(single_source_dijkstra(g, c, true));
    }
    auto t_dijk1 = std::chrono::high_resolution_clock::now();
    double apsp_sec = std::chrono::duration<double>(t_dijk1 - t_dijk0).count();
    std::cout << "[C++17] Computed " << candidates.size()
              << " full shortest-path trees in " << std::fixed << std::setprecision(4)
              << apsp_sec << "s\n";

    // 4. Solve K = 1..max_k for Random, Euclidean K-Means, and Graph p-Median
    std::ofstream curve_out(out_dir + "/optimization_curve.csv");
    curve_out << "k,method,avg_time_min,p95_time_min,cov_5min,cov_10min\n"
              << std::fixed << std::setprecision(4);

    std::mt19937_64 rng(777);
    std::uniform_int_distribution<int> uid(0, g.num_nodes() - 1);

    std::vector<int> best_facilities_k;
    std::vector<int> kmeans_facilities_k;

    auto t_opt0 = std::chrono::high_resolution_clock::now();
    for (int k = 1; k <= max_k; ++k) {
        // Average over 10 random placements for stable baseline
        double r_avg = 0, r_p95 = 0, r_c5 = 0, r_c10 = 0;
        for (int trial = 0; trial < 10; ++trial) {
            std::vector<int> rf(k);
            for (int j = 0; j < k; ++j) rf[j] = uid(rng);
            auto rm = evaluate_solution(g, rf, "Random", true);
            r_avg += rm.avg_time_min;
            r_p95 += rm.p95_time_min;
            r_c5 += rm.cov_5min;
            r_c10 += rm.cov_10min;
        }
        curve_out << k << ",Random," << r_avg / 10.0 << "," << r_p95 / 10.0
                  << "," << r_c5 / 10.0 << "," << r_c10 / 10.0 << "\n";

        auto km_fac = solve_euclidean_kmeans(g, k, 100 + k);
        auto km_m = evaluate_solution(g, km_fac, "Euclidean_KMeans", true);
        curve_out << k << ",Euclidean_KMeans," << km_m.avg_time_min << "," << km_m.p95_time_min
                  << "," << km_m.cov_5min << "," << km_m.cov_10min << "\n";

        auto pm_fac = solve_p_median_graph(g, k, candidates, dist_matrix, true);
        auto pm_m = evaluate_solution(g, pm_fac, "Graph_pMedian", true);
        curve_out << k << ",Graph_pMedian," << pm_m.avg_time_min << "," << pm_m.p95_time_min
                  << "," << pm_m.cov_5min << "," << pm_m.cov_10min << "\n";

        if (k == k_target) {
            best_facilities_k = pm_fac;
            kmeans_facilities_k = km_fac;
            std::cout << "[C++17] K=" << k << " Rush-Hour Avg Time: Random=" << r_avg / 10.0
                      << "m | K-Means=" << km_m.avg_time_min
                      << "m | Graph p-Median=" << pm_m.avg_time_min << "m\n";
        }
    }
    auto t_opt1 = std::chrono::high_resolution_clock::now();
    double opt_sec = std::chrono::duration<double>(t_opt1 - t_opt0).count();

    // 5. Save Graph Voronoi vs Euclidean Voronoi partition for K = k_target
    auto net_vor = multi_source_dijkstra(g, best_facilities_k, true);
    {
        std::ofstream out(out_dir + "/voronoi_k.csv");
        out << "id,net_owner,net_time_min,euc_owner\n" << std::fixed << std::setprecision(4);
        for (int i = 0; i < g.num_nodes(); ++i) {
            int euc_owner = 0;
            double best_euc = INF;
            for (int f = 0; f < static_cast<int>(best_facilities_k.size()); ++f) {
                int fid = best_facilities_k[f];
                double d = haversine_km(g.nodes[i].lat, g.nodes[i].lon, g.nodes[fid].lat, g.nodes[fid].lon);
                if (d < best_euc) { best_euc = d; euc_owner = f; }
            }
            out << i << "," << net_vor.owner[i] << "," << net_vor.dist_min[i] << "," << euc_owner << "\n";
        }
    }
    {
        std::ofstream out(out_dir + "/facilities_k.csv");
        out << "slot,method,node_id,lat,lon\n" << std::fixed << std::setprecision(6);
        for (int f = 0; f < static_cast<int>(best_facilities_k.size()); ++f) {
            int nid = best_facilities_k[f];
            out << f << ",Graph_pMedian," << nid << "," << g.nodes[nid].lat << "," << g.nodes[nid].lon << "\n";
        }
        for (int f = 0; f < static_cast<int>(kmeans_facilities_k.size()); ++f) {
            int nid = kmeans_facilities_k[f];
            out << f << ",Euclidean_KMeans," << nid << "," << g.nodes[nid].lat << "," << g.nodes[nid].lon << "\n";
        }
    }

    // 6. Pure Dijkstra throughput benchmark (for C++17 vs Python comparison)
    auto t_b0 = std::chrono::high_resolution_clock::now();
    double checksum = 0.0;
    for (int r = 0; r < bench_dijkstra_runs; ++r) {
        int src = (r * 13) % g.num_nodes();
        auto dists = single_source_dijkstra(g, src, true);
        checksum += dists[g.num_nodes() / 2];
    }
    auto t_b1 = std::chrono::high_resolution_clock::now();
    double bench_sec = std::chrono::duration<double>(t_b1 - t_b0).count();

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();

    {
        std::ofstream out(out_dir + "/meta.json");
        out << std::fixed << std::setprecision(5);
        out << "{\n"
            << "  \"num_nodes\": " << g.num_nodes() << ",\n"
            << "  \"num_edges\": " << g.num_edges() << ",\n"
            << "  \"k_target\": " << k_target << ",\n"
            << "  \"candidate_pool\": " << candidates.size() << ",\n"
            << "  \"apsp_seconds\": " << apsp_sec << ",\n"
            << "  \"optimization_seconds\": " << opt_sec << ",\n"
            << "  \"bench_dijkstra_runs\": " << bench_dijkstra_runs << ",\n"
            << "  \"bench_cpp_seconds\": " << bench_sec << ",\n"
            << "  \"total_seconds\": " << total_sec << ",\n"
            << "  \"checksum\": " << checksum << "\n"
            << "}\n";
    }

    std::cout << "[C++17] Benchmark: " << bench_dijkstra_runs << " full Dijkstra runs in "
              << bench_sec << "s (" << static_cast<int>(bench_dijkstra_runs / std::max(bench_sec, 1e-9))
              << " runs/sec)\n";
    return 0;
}
