#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ugo {

constexpr double INF = 1e18;
constexpr double EARTH_RADIUS_KM = 6371.0;

struct Node {
    int id = 0;
    double lat = 0.0;
    double lon = 0.0;
    double population = 1.0; // Demand weight w_v
    int zone = 0;            // 0 = West of Red River (Urban Core), 1 = East (Long Bien)
    std::string label;       // Optional landmark name
};

struct Edge {
    int to = 0;
    double dist_km = 0.0;
    double speed_kmh = 30.0;
    double congestion = 1.0; // Rush-hour multiplier (>= 1.0)
    int road_class = 0;      // 0 = local, 1 = arterial, 2 = ring/bridge
};

struct Graph {
    std::vector<Node> nodes;
    std::vector<std::vector<Edge>> adj;

    int num_nodes() const { return static_cast<int>(nodes.size()); }
    int num_edges() const {
        int total = 0;
        for (const auto& edges : adj) total += static_cast<int>(edges.size());
        return total;
    }
};

// Haversine great-circle distance in kilometers
inline double haversine_km(double lat1, double lon1, double lat2, double lon2) {
    constexpr double DEG2RAD = 3.14159265358979323846 / 180.0;
    double dlat = (lat2 - lat1) * DEG2RAD;
    double dlon = (lon2 - lon1) * DEG2RAD;
    double a = std::sin(dlat * 0.5) * std::sin(dlat * 0.5) +
               std::cos(lat1 * DEG2RAD) * std::cos(lat2 * DEG2RAD) *
               std::sin(dlon * 0.5) * std::sin(dlon * 0.5);
    return 2.0 * EARTH_RADIUS_KM * std::atan2(std::sqrt(a), std::sqrt(1.0 - a));
}

// Approximate Red River centerline longitude at a given latitude in Hanoi
inline double red_river_lon(double lat) {
    // Curves gently from NW (21.08, 105.82) through center (21.03, 105.862) to SE (20.97, 105.895)
    return 105.862 - 0.65 * (lat - 21.03) + 1.8 * (lat - 21.03) * (lat - 21.03);
}

// Build a realistic Hanoi-inspired urban road network (~2,700 nodes, ~10,500 directed edges)
inline Graph build_hanoi_graph(int grid_rows = 52, int grid_cols = 52, uint64_t seed = 2026) {
    Graph g;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> jitter(-0.00055, 0.00055);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Bounding box covering Central Hanoi + Long Bien + My Dinh + West Lake
    const double lat_min = 20.965, lat_max = 21.085;
    const double lon_min = 105.770, lon_max = 105.910;

    // Population density centers (lat, lon, weight, sigma_deg)
    struct PopCenter { double lat, lon, amp, sigma; };
    const std::vector<PopCenter> pop_centers = {
        {21.0285, 105.8542, 95.0, 0.018}, // Hoan Kiem / Old Quarter
        {21.0050, 105.8435, 85.0, 0.020}, // Hai Ba Trung / Bach Khoa
        {21.0160, 105.8270, 90.0, 0.019}, // Dong Da / Nga Tu So
        {21.0330, 105.7940, 80.0, 0.022}, // Cau Giay / My Dinh
        {21.0355, 105.8325, 70.0, 0.016}, // Ba Dinh
        {20.9960, 105.8050, 75.0, 0.018}, // Thanh Xuan
        {20.9850, 105.8550, 65.0, 0.020}, // Hoang Mai
        {21.0450, 105.8850, 58.0, 0.022}, // Long Bien (East of Red River)
    };

    // Create nodes on perturbed grid, skipping West Lake water body and Red River channel
    std::vector<std::vector<int>> grid_id(grid_rows, std::vector<int>(grid_cols, -1));
    for (int r = 0; r < grid_rows; ++r) {
        double base_lat = lat_min + (lat_max - lat_min) * r / (grid_rows - 1);
        for (int c = 0; c < grid_cols; ++c) {
            double base_lon = lon_min + (lon_max - lon_min) * c / (grid_cols - 1);
            double lat = base_lat + jitter(rng);
            double lon = base_lon + jitter(rng);

            // Skip West Lake (Ho Tay) interior
            double d_lake = std::hypot((lat - 21.057) / 0.013, (lon - 105.823) / 0.015);
            if (d_lake < 0.85) continue;

            // Skip Red River water channel
            double river_x = red_river_lon(lat);
            if (std::abs(lon - river_x) < 0.0042) continue;

            Node node;
            node.id = static_cast<int>(g.nodes.size());
            node.lat = lat;
            node.lon = lon;
            node.zone = (lon > river_x) ? 1 : 0;

            double pop = 8.0;
            for (const auto& pc : pop_centers) {
                double d2 = (lat - pc.lat) * (lat - pc.lat) + (lon - pc.lon) * (lon - pc.lon);
                pop += pc.amp * std::exp(-d2 / (2.0 * pc.sigma * pc.sigma));
            }
            node.population = pop;
            grid_id[r][c] = node.id;
            g.nodes.push_back(node);
        }
    }

    g.adj.resize(g.nodes.size());

    auto add_bidir_edge = [&](int u, int v, double speed_kmh, double congestion, int road_class) {
        double d = haversine_km(g.nodes[u].lat, g.nodes[u].lon, g.nodes[v].lat, g.nodes[v].lon);
        g.adj[u].push_back({v, d, speed_kmh, congestion, road_class});
        g.adj[v].push_back({u, d, speed_kmh, congestion, road_class});
    };

    // Connect neighboring grid intersections on the SAME side of the Red River
    const int dr[4] = {1, 0, 1, 1};
    const int dc[4] = {0, 1, 1, -1};
    for (int r = 0; r < grid_rows; ++r) {
        for (int c = 0; c < grid_cols; ++c) {
            int u = grid_id[r][c];
            if (u < 0) continue;
            for (int k = 0; k < 4; ++k) {
                int nr = r + dr[k], nc = c + dc[k];
                if (nr < 0 || nr >= grid_rows || nc < 0 || nc >= grid_cols) continue;
                int v = grid_id[nr][nc];
                if (v < 0) continue;
                if (g.nodes[u].zone != g.nodes[v].zone) continue; // Cannot cross Red River without bridge!
                if (k >= 2 && u01(rng) > 0.28) continue;          // Sparse diagonal avenues

                // Arterial grid lines every 6 cells (Ring Roads / major boulevards)
                bool is_arterial = (r % 6 == 0 && k == 1) || (c % 6 == 0 && k == 0);
                bool is_ring = (r == 10 || r == 25 || r == 40 || c == 12 || c == 28);

                double speed = is_ring ? 46.0 : (is_arterial ? 35.0 : 23.0);
                // Higher rush-hour congestion in dense urban core
                double dist_core = haversine_km(g.nodes[u].lat, g.nodes[u].lon, 21.022, 105.840);
                double core_factor = std::exp(-dist_core / 5.0);
                double cong = 1.0 + (is_ring ? 0.55 : (is_arterial ? 0.75 : 0.45)) * (0.35 + 0.85 * core_factor);
                int rclass = is_ring ? 2 : (is_arterial ? 1 : 0);

                add_bidir_edge(u, v, speed, cong, rclass);
            }
        }
    }

    // Add 4 realistic Red River Bridges connecting West Hanoi <-> Long Bien
    // Nhat Tan (North), Chuong Duong (Center), Vinh Tuy (South-Center), Thanh Tri (South)
    const std::vector<double> bridge_lats = {21.074, 21.036, 21.006, 20.978};
    for (double blat : bridge_lats) {
        int best_w = -1, best_e = -1;
        double dw = INF, de = INF;
        double rx = red_river_lon(blat);
        for (const auto& nd : g.nodes) {
            double d = haversine_km(nd.lat, nd.lon, blat, rx);
            if (nd.zone == 0 && d < dw) { dw = d; best_w = nd.id; }
            if (nd.zone == 1 && d < de) { de = d; best_e = nd.id; }
        }
        if (best_w >= 0 && best_e >= 0) {
            // Bridges have high base speed but heavy rush-hour bottleneck congestion!
            add_bidir_edge(best_w, best_e, 45.0, 2.35, 2);
        }
    }

    // Tag iconic Hanoi landmarks onto their nearest graph node
    const std::vector<std::tuple<std::string, double, double>> landmarks = {
        {"Ho Guom", 21.0285, 105.8542},
        {"DH Bach Khoa (HUST)", 21.0050, 105.8431},
        {"Cau Giay (VNU)", 21.0368, 105.7826},
        {"My Dinh Stadium", 21.0205, 105.7640},
        {"Nga Tu So", 21.0033, 105.8205},
        {"Ho Tay (West Lake)", 21.0550, 105.8420},
        {"Long Bien (AEON)", 21.0270, 105.8990},
        {"Times City", 20.9950, 105.8680},
    };
    for (const auto& [name, lat, lon] : landmarks) {
        int best = 0;
        double bd = INF;
        for (const auto& nd : g.nodes) {
            double d = haversine_km(nd.lat, nd.lon, lat, lon);
            if (d < bd) { bd = d; best = nd.id; }
        }
        g.nodes[best].label = name;
    }

    return g;
}

} // namespace ugo
