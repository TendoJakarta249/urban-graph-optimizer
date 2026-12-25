"""
Generate 5 publication-grade urban graph & geospatial visualizations in assets/.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#0B1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "grid.color": "#334155",
        "grid.alpha": 0.35,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
    }
)


def build_edge_segments(nodes_df: pd.DataFrame, edges_df: pd.DataFrame):
    coords = nodes_df.set_index("id")[["lon", "lat"]].to_dict("index")
    # Deduplicate undirected display segments
    undir = edges_df[edges_df["u"] < edges_df["v"]]
    segs_local, segs_major = [], []
    for row in undir.itertuples():
        c1, c2 = coords[row.u], coords[row.v]
        seg = [(c1["lon"], c1["lat"]), (c2["lon"], c2["lat"])]
        if row.road_class >= 1:
            segs_major.append(seg)
        else:
            segs_local.append(seg)
    return segs_local, segs_major


def draw_red_river(ax):
    lats = np.linspace(20.965, 21.085, 100)
    lons = 105.862 - 0.65 * (lats - 21.03) + 1.8 * (lats - 21.03) ** 2
    ax.plot(lons, lats, color="#0EA5E9", linewidth=7.5, alpha=0.22, zorder=1)
    ax.plot(lons, lats, color="#38BDF8", linewidth=1.8, linestyle="--", alpha=0.45, zorder=1)
    ax.text(105.875, 21.064, "Red River\n(Song Hong)", color="#7DD3FC", fontsize=8, ha="center", alpha=0.85)


def annotate_landmarks(ax, nodes_df: pd.DataFrame):
    lm = nodes_df[nodes_df["label"].notna() & (nodes_df["label"] != "")]
    for row in lm.itertuples():
        ax.scatter(row.lon, row.lat, s=36, color="#F8FAFC", edgecolor="#0F172A", linewidth=0.9, zorder=6)
        ax.text(
            row.lon + 0.0022,
            row.lat + 0.0018,
            row.label,
            fontsize=7.2,
            color="#F8FAFC",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0F172A", edgecolor="#475569", alpha=0.78),
            zorder=7,
        )


def plot_isochrone_maps(nodes_df, edges_df, iso_df):
    merged = nodes_df.merge(iso_df, on="id")
    segs_local, segs_major = build_edge_segments(nodes_df, edges_df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), dpi=160, sharex=True, sharey=True)
    panels = [
        ("time_offpeak_min", "Off-Peak Traffic (Base Speed)", axes[0]),
        ("time_rush_min", "Rush-Hour Traffic (Congested Bridges & Core)", axes[1]),
    ]

    for col, title, ax in panels:
        draw_red_river(ax)
        ax.add_collection(LineCollection(segs_local, colors="#334155", linewidths=0.45, alpha=0.45, zorder=2))
        ax.add_collection(LineCollection(segs_major, colors="#475569", linewidths=0.9, alpha=0.65, zorder=2))

        sc = ax.scatter(
            merged["lon"],
            merged["lat"],
            c=np.clip(merged[col], 0, 26),
            cmap="plasma_r",
            s=14,
            alpha=0.92,
            vmin=0,
            vmax=26,
            zorder=4,
        )
        annotate_landmarks(ax, nodes_df)

        # Highlight Ho Guom origin
        origin = merged[merged["label"] == "Ho Guom"].iloc[0]
        ax.scatter(origin["lon"], origin["lat"], s=180, marker="*", color="#22C55E", edgecolor="white", linewidth=1.2, zorder=8)

        pct_10 = (merged[col] <= 10.0).mean() * 100
        pct_15 = (merged[col] <= 15.0).mean() * 100
        ax.set_title(f"{title}\nReachable <=10m: {pct_10:.1f}% | <=15m: {pct_15:.1f}% of Hanoi", fontsize=11, pad=10)
        ax.set_xlabel("Longitude")
        ax.set_aspect("equal")

    axes[0].set_ylabel("Latitude")
    fig.subplots_adjust(left=0.06, right=0.89, top=0.84, bottom=0.10, wspace=0.08)
    cbar_ax = fig.add_axes([0.91, 0.12, 0.016, 0.70])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label("Shortest Driving Time from Ho Guom (minutes)", color="#E2E8F0", fontsize=10)

    fig.suptitle("Hanoi Isochrone Travel-Time Map (C++17 Dijkstra on Road Network)", fontsize=14, fontweight="bold", y=0.96)
    plt.savefig(ASSETS / "hanoi_isochrone_map.png")
    plt.close()


def plot_voronoi_comparison(nodes_df, edges_df, vor_df, fac_df):
    merged = nodes_df.merge(vor_df, on="id")
    opt_fac = fac_df[fac_df["method"] == "Graph_pMedian"]
    segs_local, segs_major = build_edge_segments(nodes_df, edges_df)

    mismatch_pct = (merged["net_owner"] != merged["euc_owner"]).mean() * 100.0
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), dpi=160, sharex=True, sharey=True)
    panels = [
        ("euc_owner", "Naive Euclidean Voronoi (Straight-Line Distance)\nIgnores Red River & Bridge Bottlenecks", axes[0]),
        ("net_owner", f"True Graph Network Voronoi (Multi-Source Dijkstra)\n{mismatch_pct:.1f}% of Nodes Reassigned by Actual Road Time!", axes[1]),
    ]

    for col, title, ax in panels:
        draw_red_river(ax)
        ax.add_collection(LineCollection(segs_local, colors="#334155", linewidths=0.4, alpha=0.4, zorder=2))
        ax.add_collection(LineCollection(segs_major, colors="#64748B", linewidths=0.85, alpha=0.6, zorder=2))

        ax.scatter(
            merged["lon"],
            merged["lat"],
            c=[cmap(int(o) % 10) for o in merged[col]],
            s=15,
            alpha=0.85,
            zorder=4,
        )
        # Highlight mismatched nodes on right panel
        if col == "net_owner":
            mm = merged[merged["net_owner"] != merged["euc_owner"]]
            ax.scatter(mm["lon"], mm["lat"], facecolors="none", edgecolors="#FACC15", s=26, linewidths=0.75, zorder=5, label=f"Reassigned nodes ({len(mm)})")
            ax.legend(loc="lower left", facecolor="#0F172A", edgecolor="#475569", fontsize=9)

        ax.scatter(opt_fac["lon"], opt_fac["lat"], s=210, marker="*", color="#FACC15", edgecolor="#0F172A", linewidth=1.2, zorder=7)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel("Longitude")
        ax.set_aspect("equal")

    axes[0].set_ylabel("Latitude")
    fig.suptitle("Why Euclidean Distance Fails in Urban Networks: Graph Voronoi vs. Straight-Line", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS / "network_voronoi_vs_euclidean.png")
    plt.close()


def plot_optimal_facilities(nodes_df, edges_df, vor_df, fac_df, curve_df, k_target):
    merged = nodes_df.merge(vor_df, on="id")
    opt_fac = fac_df[fac_df["method"] == "Graph_pMedian"]
    km_fac = fac_df[fac_df["method"] == "Euclidean_KMeans"]
    segs_local, segs_major = build_edge_segments(nodes_df, edges_df)

    sub = curve_df[curve_df["k"] == k_target].set_index("method")
    avg_opt = sub.loc["Graph_pMedian", "avg_time_min"]
    avg_km = sub.loc["Euclidean_KMeans", "avg_time_min"]
    avg_rnd = sub.loc["Random", "avg_time_min"]
    cov5 = sub.loc["Graph_pMedian", "cov_5min"] * 100

    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=160)
    draw_red_river(ax)
    ax.add_collection(LineCollection(segs_local, colors="#334155", linewidths=0.45, alpha=0.4, zorder=2))
    ax.add_collection(LineCollection(segs_major, colors="#475569", linewidths=0.9, alpha=0.65, zorder=2))

    sc = ax.scatter(
        merged["lon"],
        merged["lat"],
        c=merged["population"],
        cmap="inferno",
        s=18,
        alpha=0.78,
        zorder=3,
    )
    ax.scatter(
        km_fac["lon"],
        km_fac["lat"],
        s=130,
        marker="^",
        color="#38BDF8",
        edgecolor="#0F172A",
        linewidth=1.1,
        zorder=6,
        label=f"Euclidean K-Means Stations (Avg: {avg_km:.2f} min)",
    )
    ax.scatter(
        opt_fac["lon"],
        opt_fac["lat"],
        s=260,
        marker="*",
        color="#22C55E",
        edgecolor="#0F172A",
        linewidth=1.3,
        zorder=7,
        label=f"Graph p-Median Optimal Stations (Avg: {avg_opt:.2f} min)",
    )

    for row in opt_fac.itertuples():
        ax.text(row.lon + 0.002, row.lat - 0.0028, f"S{row.slot + 1}", color="#86EFAC", fontsize=8.5, fontweight="bold", zorder=8)

    annotate_landmarks(ax, nodes_df)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Population Demand Weight (w_v)", color="#E2E8F0")

    ax.set_title(
        f"Optimal Facility Location (K={k_target} EV / Emergency Stations in Hanoi Rush-Hour)\n"
        f"Graph p-Median beats Random ({avg_rnd:.2f}m -> {avg_opt:.2f}m) | {cov5:.1f}% Population <= 5 min",
        fontsize=11.5,
        pad=12,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.legend(loc="lower left", facecolor="#0F172A", edgecolor="#475569", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(ASSETS / "optimal_facility_locations.png")
    plt.close()


def plot_optimization_curves(curve_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)

    styles = {
        "Random": ("#F43F5E", "--", "o", "Random Placement (Baseline)"),
        "Euclidean_KMeans": ("#38BDF8", "-.", "s", "Weighted Euclidean K-Means"),
        "Graph_pMedian": ("#10B981", "-", "*", "Graph p-Median (Greedy + Teitz-Bart)"),
    }

    for method, (color, ls, mk, label) in styles.items():
        sub = curve_df[curve_df["method"] == method].sort_values("k")
        ax1.plot(sub["k"], sub["avg_time_min"], color=color, linestyle=ls, marker=mk, linewidth=2.2, markersize=6.5, label=label)

    ax1.set_xlabel("Number of Stations (K)", fontsize=10.5)
    ax1.set_ylabel("Pop-Weighted Avg Travel Time (minutes)", fontsize=10.5)
    ax1.set_title("Elbow Curve: Travel Time vs. Number of Facilities", fontsize=12, pad=10)
    ax1.grid(True, linestyle="--")
    ax1.legend(facecolor="#0F172A", edgecolor="#475569", fontsize=9)

    opt = curve_df[curve_df["method"] == "Graph_pMedian"].sort_values("k")
    ax2.plot(opt["k"], opt["cov_5min"] * 100, color="#F59E0B", marker="o", linewidth=2.3, label="Covered within <= 5 min (%)")
    ax2.plot(opt["k"], opt["cov_10min"] * 100, color="#38BDF8", marker="s", linewidth=2.3, label="Covered within <= 10 min (%)")
    ax2.axhline(90, color="#94A3B8", linestyle=":", alpha=0.65, label="90% SLA Target")
    ax2.set_xlabel("Number of Stations (K)", fontsize=10.5)
    ax2.set_ylabel("Population Coverage (%)", fontsize=10.5)
    ax2.set_title("Service Coverage Growth (Graph p-Median, Rush-Hour)", fontsize=12, pad=10)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="lower right", facecolor="#0F172A", edgecolor="#475569", fontsize=9)

    plt.tight_layout()
    plt.savefig(ASSETS / "elbow_and_coverage_curve.png")
    plt.close()


def plot_benchmark(bench_df, meta):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    x = np.arange(len(bench_df))
    w = 0.35

    ax1.bar(x - w / 2, bench_df["python_sec"], width=w, color="#F43F5E", label="Pure Python (heapq)")
    ax1.bar(x + w / 2, bench_df["cpp_sec"], width=w, color="#10B981", label="C++17 (-O3 priority_queue)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r} runs" for r in bench_df["runs"]], fontsize=10)
    ax1.set_ylabel("Execution Time in Seconds (log scale)", fontsize=10)
    ax1.set_title(f"Dijkstra Speed ({meta['num_nodes']:,} nodes, {meta['num_edges']:,} edges)", fontsize=11.5, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(facecolor="#0F172A", edgecolor="#475569")

    for i, row in bench_df.iterrows():
        ax1.text(i - w / 2, row["python_sec"] * 1.15, f"{row['python_sec']:.2f}s", ha="center", fontsize=8.5, color="#FDA4AF")
        ax1.text(i + w / 2, row["cpp_sec"] * 1.15, f"{row['cpp_sec']:.3f}s", ha="center", fontsize=8.5, color="#6EE7B7")

    bars = ax2.bar(x, bench_df["speedup"], width=0.45, color="#38BDF8")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r} runs" for r in bench_df["runs"]], fontsize=10)
    ax2.set_ylabel("Speedup Multiplier (x faster)", fontsize=10)
    ax2.set_title("C++17 Speedup over Pure Python", fontsize=11.5, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_ylim(0, bench_df["speedup"].max() * 1.24)
    for b, sp in zip(bars, bench_df["speedup"]):
        ax2.text(b.get_x() + b.get_width() / 2, sp + bench_df["speedup"].max() * 0.03, f"{sp:.1f}x", ha="center", fontsize=10.5, fontweight="bold", color="#7DD3FC")

    plt.tight_layout()
    plt.savefig(ASSETS / "cpp_vs_python_graph_benchmark.png")
    plt.close()


def main():
    nodes_df = pd.read_csv(RESULTS / "nodes.csv")
    edges_df = pd.read_csv(RESULTS / "edges.csv")
    iso_df = pd.read_csv(RESULTS / "isochrones.csv")
    vor_df = pd.read_csv(RESULTS / "voronoi_k.csv")
    fac_df = pd.read_csv(RESULTS / "facilities_k.csv")
    curve_df = pd.read_csv(RESULTS / "optimization_curve.csv")
    bench_df = pd.read_csv(RESULTS / "benchmark.csv")
    with open(RESULTS / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    plot_isochrone_maps(nodes_df, edges_df, iso_df)
    plot_voronoi_comparison(nodes_df, edges_df, vor_df, fac_df)
    plot_optimal_facilities(nodes_df, edges_df, vor_df, fac_df, curve_df, int(meta["k_target"]))
    plot_optimization_curves(curve_df)
    plot_benchmark(bench_df, meta)
    print(f"Successfully generated all 5 urban graph charts in {ASSETS}")


if __name__ == "__main__":
    main()
