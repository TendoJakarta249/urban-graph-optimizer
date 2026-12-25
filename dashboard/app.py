"""
Interactive Streamlit Dashboard for Urban Graph Optimizer (Hanoi Road Network).
Run locally: streamlit run dashboard/app.py
"""

import heapq
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

st.set_page_config(page_title="Urban Graph Optimizer", page_icon="🗺️", layout="wide")
st.title("🗺️ Urban Graph Optimizer — Hanoi Isochrones & Optimal Facility Location")
st.markdown(
    "**Graph Theory (Dijkstra + Network Voronoi + p-Median Optimization)** trên mạng lưới giao thông đô thị Hà Nội — "
    "Lõi tính toán **C++17 (`-O3`)** kết hợp trực quan hóa tương tác bằng Python."
)


@st.cache_data
def load_data():
    nodes = pd.read_csv(RESULTS / "nodes.csv")
    edges = pd.read_csv(RESULTS / "edges.csv")
    curve = pd.read_csv(RESULTS / "optimization_curve.csv")
    with open(RESULTS / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return nodes, edges, curve, meta


nodes_df, edges_df, curve_df, meta = load_data()

tab1, tab2, tab3 = st.tabs(["⏱️ Live Isochrone Explorer", "📍 Optimization Curve (K=1..15)", "📊 Full C++17 Visual Report"])

with tab1:
    st.subheader("Khám phá Bản đồ Đẳng thời (Isochrone Map) từ bất kỳ địa điểm nào")
    landmarks = nodes_df[nodes_df["label"].notna() & (nodes_df["label"] != "")]
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        chosen_lm = st.selectbox("Chọn điểm xuất phát:", landmarks["label"].tolist(), index=0)
    with c2:
        rush_hour = st.checkbox("Giờ cao điểm (Rush-Hour)", value=True)
    with c3:
        max_min = st.slider("Ngưỡng thời gian (phút)", 5, 25, 12)

    src_id = int(landmarks[landmarks["label"] == chosen_lm].iloc[0]["id"])
    n = len(nodes_df)
    adj = [[] for _ in range(n)]
    for row in edges_df.itertuples():
        mult = row.congestion if rush_hour else 1.0
        w = (row.dist_km / row.speed_kmh) * 60.0 * mult
        adj[row.u].append((row.v, w))

    dist = [1e18] * n
    dist[src_id] = 0.0
    pq = [(0.0, src_id)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    dist_arr = np.array(dist)
    reachable_mask = dist_arr <= max_min
    pop_cov = nodes_df.loc[reachable_mask, "population"].sum() / nodes_df["population"].sum() * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Tổng số nút giao đồ thị", f"{n:,}")
    m2.metric(f"Nút đến được trong <= {max_min} phút", f"{int(reachable_mask.sum()):,} ({reachable_mask.mean()*100:.1f}%)")
    m3.metric(f"Dân số tiếp cận <= {max_min} phút", f"{pop_cov:.1f}%")

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    sc = ax.scatter(
        nodes_df["lon"],
        nodes_df["lat"],
        c=np.clip(dist_arr, 0, 25),
        cmap="plasma_r",
        s=14,
        vmin=0,
        vmax=25,
    )
    origin = nodes_df.iloc[src_id]
    ax.scatter(origin["lon"], origin["lat"], s=200, marker="*", color="#22C55E", edgecolor="black", zorder=5)
    ax.set_title(f"Isochrone from {chosen_lm} ({'Rush-Hour' if rush_hour else 'Off-Peak'})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    plt.colorbar(sc, ax=ax, label="Travel Time (minutes)")
    st.pyplot(fig)

with tab2:
    st.subheader("So sánh Random vs. Euclidean K-Means vs. Graph p-Median (K = 1..15)")
    pivot = curve_df.pivot(index="k", columns="method", values="avg_time_min")
    st.line_chart(pivot)
    st.dataframe(curve_df, use_container_width=True, hide_index=True)

with tab3:
    charts = [
        ("1. Bản đồ Đẳng thời (Isochrone: Off-Peak vs Rush-Hour)", "hanoi_isochrone_map.png"),
        ("2. Graph Network Voronoi vs. Euclidean Voronoi", "network_voronoi_vs_euclidean.png"),
        ("3. Vị trí Tối ưu cho K=8 Trạm Sạc EV / Cứu hỏa", "optimal_facility_locations.png"),
        ("4. Đường cong Tối ưu & Tỷ lệ phủ dân số (K=1..15)", "elbow_and_coverage_curve.png"),
        ("5. Benchmark Hiệu năng C++17 vs. Pure Python", "cpp_vs_python_graph_benchmark.png"),
    ]
    for title, fname in charts:
        p = ASSETS / fname
        if p.exists():
            st.markdown(f"#### {title}")
            st.image(str(p), use_container_width=True)
