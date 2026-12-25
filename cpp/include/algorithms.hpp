#pragma once

#include "graph.hpp"
#include <numeric>
#include <tuple>

namespace ugo {

struct VoronoiResult {
    std::vector<double> dist_min; // Shortest travel time (minutes) to nearest facility
    std::vector<int> owner;       // Index of nearest facility [0..K-1]
};

struct OptimizationMetrics {
    int k = 0;
    std::string method;
    double avg_time_min = 0.0;
    double p95_time_min = 0.0;
    double cov_5min = 0.0;
    double cov_10min = 0.0;
    std::vector<int> facility_nodes;
};

// Multi-Source Dijkstra returning travel time (minutes) and Voronoi owner for every node
inline VoronoiResult multi_source_dijkstra(
    const Graph& g,
    const std::vector<int>& sources,
    bool rush_hour = false
) {
    const int n = g.num_nodes();
    VoronoiResult res;
    res.dist_min.assign(n, INF);
    res.owner.assign(n, -1);

    using State = std::pair<double, int>;
    std::priority_queue<State, std::vector<State>, std::greater<State>> pq;

    for (int i = 0; i < static_cast<int>(sources.size()); ++i) {
        int s = sources[i];
        if (s >= 0 && s < n && res.dist_min[s] > 0.0) {
            res.dist_min[s] = 0.0;
            res.owner[s] = i;
            pq.push({0.0, s});
        }
    }

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > res.dist_min[u]) continue;

        for (const auto& e : g.adj[u]) {
            double mult = rush_hour ? e.congestion : 1.0;
            double w_min = (e.dist_km / e.speed_kmh) * 60.0 * mult;
            double nd = d + w_min;
            if (nd < res.dist_min[e.to]) {
                res.dist_min[e.to] = nd;
                res.owner[e.to] = res.owner[u];
                pq.push({nd, e.to});
            }
        }
    }
    return res;
}

// Single-source convenience wrapper for Isochrone computation
inline std::vector<double> single_source_dijkstra(const Graph& g, int source, bool rush_hour = false) {
    return multi_source_dijkstra(g, {source}, rush_hour).dist_min;
}

// Evaluate population-weighted average time, 95th percentile, and 5/10-min coverage
inline OptimizationMetrics evaluate_solution(
    const Graph& g,
    const std::vector<int>& facilities,
    const std::string& method,
    bool rush_hour = false
) {
    auto vor = multi_source_dijkstra(g, facilities, rush_hour);
    double total_pop = 0.0;
    double weighted_sum = 0.0;
    double pop_5 = 0.0, pop_10 = 0.0;

    std::vector<std::pair<double, double>> time_pop;
    time_pop.reserve(g.num_nodes());

    for (int i = 0; i < g.num_nodes(); ++i) {
        double t = vor.dist_min[i];
        double p = g.nodes[i].population;
        if (t >= INF * 0.5) continue;
        total_pop += p;
        weighted_sum += t * p;
        if (t <= 5.0) pop_5 += p;
        if (t <= 10.0) pop_10 += p;
        time_pop.emplace_back(t, p);
    }

    std::sort(time_pop.begin(), time_pop.end());
    double cum = 0.0, p95 = 0.0;
    for (const auto& [t, p] : time_pop) {
        cum += p;
        if (cum >= 0.95 * total_pop) {
            p95 = t;
            break;
        }
    }

    OptimizationMetrics m;
    m.k = static_cast<int>(facilities.size());
    m.method = method;
    m.avg_time_min = weighted_sum / std::max(total_pop, 1e-9);
    m.p95_time_min = p95;
    m.cov_5min = pop_5 / std::max(total_pop, 1e-9);
    m.cov_10min = pop_10 / std::max(total_pop, 1e-9);
    m.facility_nodes = facilities;
    return m;
}

// Select M well-spaced high-demand candidate nodes for p-Median optimization
inline std::vector<int> build_candidate_pool(const Graph& g, int pool_size = 160) {
    // Stride + high-population selection for full spatial coverage
    std::vector<int> candidates;
    int n = g.num_nodes();
    int step = std::max(1, n / pool_size);
    for (int i = 0; i < n; i += step) {
        candidates.push_back(i);
    }
    // Always include landmarks
    for (int i = 0; i < n; ++i) {
        if (!g.nodes[i].label.empty()) {
            if (std::find(candidates.begin(), candidates.end(), i) == candidates.end()) {
                candidates.push_back(i);
            }
        }
    }
    return candidates;
}

// Solve the Graph p-Median Problem: Greedy Initialization + Teitz-Bart Swap Local Search
inline std::vector<int> solve_p_median_graph(
    const Graph& g,
    int k,
    const std::vector<int>& candidates,
    const std::vector<std::vector<double>>& dist_matrix,
    bool rush_hour = false
) {
    (void)rush_hour;
    const int n = g.num_nodes();
    const int m = static_cast<int>(candidates.size());

    // 1. Greedy marginal gain initialization
    std::vector<int> selected_idx;
    std::vector<bool> used(m, false);
    std::vector<double> cur_best(n, INF);

    for (int step = 0; step < k; ++step) {
        int best_c = -1;
        double best_obj = INF;
        for (int c = 0; c < m; ++c) {
            if (used[c]) continue;
            double obj = 0.0;
            const auto& dc = dist_matrix[c];
            for (int v = 0; v < n; ++v) {
                double d = (dc[v] < cur_best[v]) ? dc[v] : cur_best[v];
                obj += g.nodes[v].population * d;
            }
            if (obj < best_obj) {
                best_obj = obj;
                best_c = c;
            }
        }
        if (best_c < 0) break;
        used[best_c] = true;
        selected_idx.push_back(best_c);
        for (int v = 0; v < n; ++v) {
            if (dist_matrix[best_c][v] < cur_best[v]) cur_best[v] = dist_matrix[best_c][v];
        }
    }

    // Helper to compute exact objective for a candidate index set
    auto eval_obj = [&](const std::vector<int>& idxs) -> double {
        double obj = 0.0;
        for (int v = 0; v < n; ++v) {
            double best_d = INF;
            for (int c : idxs) {
                if (dist_matrix[c][v] < best_d) best_d = dist_matrix[c][v];
            }
            obj += g.nodes[v].population * best_d;
        }
        return obj;
    };

    // 2. Teitz-Bart 1-swap local search until local optimum
    double current_obj = eval_obj(selected_idx);
    bool improved = true;
    int max_iters = 15;
    while (improved && max_iters-- > 0) {
        improved = false;
        for (int pos = 0; pos < static_cast<int>(selected_idx.size()); ++pos) {
            int old_c = selected_idx[pos];
            int best_swap = -1;
            double best_swap_obj = current_obj;

            // Precompute min distance excluding slot `pos`
            std::vector<double> excl_best(n, INF);
            for (int j = 0; j < static_cast<int>(selected_idx.size()); ++j) {
                if (j == pos) continue;
                const auto& dj = dist_matrix[selected_idx[j]];
                for (int v = 0; v < n; ++v) {
                    if (dj[v] < excl_best[v]) excl_best[v] = dj[v];
                }
            }

            for (int c = 0; c < m; ++c) {
                if (used[c]) continue;
                double obj = 0.0;
                const auto& dc = dist_matrix[c];
                for (int v = 0; v < n; ++v) {
                    double d = (dc[v] < excl_best[v]) ? dc[v] : excl_best[v];
                    obj += g.nodes[v].population * d;
                }
                if (obj + 1e-6 < best_swap_obj) {
                    best_swap_obj = obj;
                    best_swap = c;
                }
            }

            if (best_swap >= 0) {
                used[old_c] = false;
                used[best_swap] = true;
                selected_idx[pos] = best_swap;
                current_obj = best_swap_obj;
                improved = true;
            }
        }
    }

    std::vector<int> result;
    result.reserve(selected_idx.size());
    for (int idx : selected_idx) result.push_back(candidates[idx]);
    return result;
}

// Baseline 1: Weighted Euclidean K-Means snapped to nearest road node
inline std::vector<int> solve_euclidean_kmeans(const Graph& g, int k, uint64_t seed = 101) {
    const int n = g.num_nodes();
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> uid(0, n - 1);

    std::vector<double> clat(k), clon(k);
    for (int i = 0; i < k; ++i) {
        int idx = uid(rng);
        clat[i] = g.nodes[idx].lat;
        clon[i] = g.nodes[idx].lon;
    }

    std::vector<int> assign(n, 0);
    for (int iter = 0; iter < 25; ++iter) {
        for (int v = 0; v < n; ++v) {
            int best = 0;
            double bd = INF;
            for (int c = 0; c < k; ++c) {
                double d = (g.nodes[v].lat - clat[c]) * (g.nodes[v].lat - clat[c]) +
                           (g.nodes[v].lon - clon[c]) * (g.nodes[v].lon - clon[c]);
                if (d < bd) { bd = d; best = c; }
            }
            assign[v] = best;
        }
        std::vector<double> slat(k, 0.0), slon(k, 0.0), sw(k, 0.0);
        for (int v = 0; v < n; ++v) {
            int c = assign[v];
            double w = g.nodes[v].population;
            slat[c] += g.nodes[v].lat * w;
            slon[c] += g.nodes[v].lon * w;
            sw[c] += w;
        }
        for (int c = 0; c < k; ++c) {
            if (sw[c] > 0.0) {
                clat[c] = slat[c] / sw[c];
                clon[c] = slon[c] / sw[c];
            }
        }
    }

    std::vector<int> facilities;
    for (int c = 0; c < k; ++c) {
        int best_v = 0;
        double bd = INF;
        for (int v = 0; v < n; ++v) {
            double d = haversine_km(g.nodes[v].lat, g.nodes[v].lon, clat[c], clon[c]);
            if (d < bd) { bd = d; best_v = v; }
        }
        facilities.push_back(best_v);
    }
    return facilities;
}

} // namespace ugo
