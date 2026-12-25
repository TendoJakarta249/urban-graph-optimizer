# 🗺️ Urban Graph Optimizer — Hanoi Isochrones, Network Voronoi & Optimal Facility Location

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17%20(-O3)-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17"/>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Math-Graph%20Theory%20%26%20p--Median-10B981?style=for-the-badge" alt="Graph Theory"/>
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License"/>
</p>

> **Ứng dụng Lý thuyết Đồ thị & Tối ưu tổ hợp trên mạng lưới giao thông đô thị Hà Nội (2.482 nút giao, 12.206 đoạn đường có hướng): Tính Bản đồ Đẳng thời (Isochrone), Biểu đồ Voronoi trên đồ thị (Network Voronoi) và giải bài toán chọn vị trí tối ưu ($p$-Median) cho trạm sạc xe điện / trạm cứu hỏa bằng lõi C++17 (`-O3`).**

---

## 🎯 Bài toán & Điểm nhấn của Project

Khi quy hoạch hạ tầng đô thị (trạm sạc xe điện EV, trạm cứu hỏa, kho giao hàng nhanh), khoảng cách **đường chim bay (Euclidean)** thường dẫn đến các quyết định sai lầm nghiêm trọng vì nó bỏ qua **sông Hồng, Hồ Tây, cầu vượt, đường vành đai và ùn tắc giờ cao điểm**.

Dự án này giải quyết trọn vẹn bài toán bằng tư duy **Toán học rời rạc + Tối ưu hiệu năng C++17**:

1. **Bản đồ Đẳng thời (Isochrone Map):** Từ Hồ Gươm (hoặc bất kỳ điểm nào), trong vòng 10 và 15 phút có thể tiếp cận bao nhiêu % diện tích & dân số Hà Nội ở khung giờ thấp điểm vs. giờ cao điểm?
2. **Graph Network Voronoi vs. Euclidean Voronoi:** Chứng minh trực quan lý do phân vùng theo đường chim bay gán sai **6.8% nút giao** (169 nút ven sông Hồng và Hồ Tây) so với thời gian di chuyển thực tế trên đồ thị.
3. **Tối ưu vị trí đặt $K$ trạm ($p$-Median Problem):** Giải bài toán NP-hard chọn $K$ điểm đặt tối ưu bằng **Greedy Marginal Gain + Teitz-Bart 1-Swap Local Search** trên lõi C++17, so sánh trực tiếp với **Random Placement** và **Weighted Euclidean K-Means**.
4. **Benchmark Hiệu năng C++17 vs. Python:** Đạt tốc độ **1.566 lượt Dijkstra toàn đồ thị / giây** — nhanh gấp **~14x** so với Python `heapq`.

---

## 🧮 Nền tảng Toán học (Mathematical Formulation)

### 1. Mô hình đồ thị giao thông có trọng số thời gian
Mạng lưới đường bộ được mô hình hóa thành đồ thị có hướng $G = (V, E)$ gồm $|V| = 2.482$ nút giao và $|E| = 12.206$ đoạn đường (bao gồm Hồ Tây, sông Hồng và 4 cây cầu huyết mạch: Nhật Tân, Chương Dương, Vĩnh Tuy, Thanh Trì). Thời gian di chuyển qua cạnh $e = (u, v)$ là:

$$w(e) = \frac{d_{\text{Haversine}}(u, v)}{v_{\text{base}}(e)} \cdot 60 \cdot \gamma(e) \quad (\text{phút})$$

trong đó $\gamma(e) \ge 1$ là hệ số ùn tắc giờ cao điểm (tăng mạnh tại vùng lõi trung tâm và các cây cầu qua sông Hồng).

### 2. Multi-Source Dijkstra & Biểu đồ Voronoi trên đồ thị
Với tập $K$ trạm $S = \{s_1, s_2, \dots, s_K\} \subset V$, khoảng cách ngắn nhất trên đồ thị đến trạm gần nhất là:

$$d_G(v, S) = \min_{s_i \in S} d_G(v, s_i)$$

Biểu đồ **Network Voronoi** phân hoạch $V$ thành $K$ vùng phục vụ $V_i = \{v \in V \mid \arg\min_{j} d_G(v, s_j) = i\}$ chỉ bằng **một lần chạy Multi-Source Dijkstra** độ phức tạp $\mathcal{O}((|V| + |E|)\log |V|)$.

### 3. Bài toán chọn vị trí tối ưu ($p$-Median trên đồ thị)
Mỗi nút $v \in V$ mang trọng số nhu cầu dân số $w_v > 0$. Mục tiêu là tìm tập $S \subset V$ gồm đúng $K$ trạm để cực tiểu hóa **thời gian di chuyển trung bình có trọng số dân số**:

$$\min_{S \subset V,\; |S| = K} \; \frac{1}{\sum_{v \in V} w_v} \sum_{v \in V} w_v \cdot d_G(v, S)$$

Engine C++17 tính trước ma trận khoảng cách ngắn nhất cho 173 nút ứng viên trong **0.165 giây**, sau đó kết hợp:
* **Bước 1 (Greedy Initialization):** Chọn tuần tự nút làm giảm hàm mục tiêu nhiều nhất ở mỗi bước.
* **Bước 2 (Teitz-Bart Local Search):** Thử hoán đổi từng cặp $(s_{\text{old}} \in S, s_{\text{new}} \notin S)$ cho đến khi đạt cực tiểu địa phương.

---

## 📊 Kết quả Trực quan hóa & Phát hiện (Key Insights)

### 1. Bản đồ Đẳng thời từ Hồ Gươm: Giờ thấp điểm vs. Giờ cao điểm
![Hanoi Isochrone Map](assets/hanoi_isochrone_map.png)

* Ở giờ thấp điểm, trong **15 phút** từ Hồ Gươm có thể tiếp cận tới **73.0%** diện tích mạng lưới đô thị.
* Khi bước vào **giờ cao điểm**, các điểm nghẽn cầu qua sông Hồng và vùng lõi khiến độ phủ 15 phút sụt giảm mạnh xuống còn **29.9%** (và độ phủ 10 phút giảm từ **30.0%** xuống **10.8%**).

### 2. Graph Network Voronoi vs. Euclidean Voronoi
![Network Voronoi vs Euclidean](assets/network_voronoi_vs_euclidean.png)

* Với cùng 8 trạm tối ưu, **169 nút giao (6.8%)** bị gán nhầm trạm gần nhất nếu chỉ dùng khoảng cách đường chim bay — tập trung chủ yếu dọc hai bờ sông Hồng và khu vực vòng quanh Hồ Tây.

### 3. Vị trí tối ưu cho $K = 8$ Trạm Sạc EV / Trạm Cứu hỏa
![Optimal Facility Locations](assets/optimal_facility_locations.png)

* Với $K = 8$ trạm trong giờ cao điểm, **Graph $p$-Median** giảm thời gian di chuyển trung bình từ **7.91 phút** (đặt ngẫu nhiên) xuống còn **5.05 phút** (**giảm 36.2%**), vượt trội hơn cả **Euclidean K-Means** (**5.28 phút**) và phủ tới **52.1% dân số trong $\le 5$ phút** (**96.6% trong $\le 10$ phút**).

### 4. Đường cong tối ưu (Elbow Curve) & Tỷ lệ phủ dân số ($K = 1 \dots 15$)
![Optimization Elbow and Coverage Curve](assets/elbow_and_coverage_curve.png)

* Đồ thị cho thấy "điểm khuỷu tay" (diminishing returns) rơi vào khoảng **$K = 7 \dots 10$ trạm**: từ $K = 7$ trở đi đã đạt mốc SLA **>94.6% dân số tiếp cận trong $\le 10$ phút** ngay cả giờ cao điểm.

### 5. Benchmark hiệu năng: C++17 (`-O3`) vs. Pure Python (`heapq`)
![C++17 vs Python Graph Benchmark](assets/cpp_vs_python_graph_benchmark.png)

| Số lượt Dijkstra toàn đồ thị | Pure Python (`heapq`) | C++17 (`-O3`) | Tốc độ tăng (Speedup) |
|---:|---:|---:|---:|
| **25 lượt** | 0.2151 s | 0.0160 s | **13.5x** |
| **50 lượt** | 0.4496 s | 0.0319 s | **14.1x** |
| **100 lượt** | 0.8962 s | 0.0638 s | **14.0x** |
| **200 lượt** | *~1.79 s (ước tính)* | **0.1277 s** | **~1,566 lượt/giây** |

---

## 🏗️ Cấu trúc Project

```text
urban-graph-optimizer/
├── cpp/
│   ├── include/
│   │   ├── graph.hpp           # Xây dựng đồ thị đô thị Hà Nội (sông Hồng, cầu, mật độ dân số)
│   │   └── algorithms.hpp      # Multi-Source Dijkstra, Network Voronoi, K-Means & p-Median
│   └── src/
│       └── main.cpp            # CLI thực thi tối ưu K=1..15, xuất CSV/JSON & đo benchmark
├── python/
│   ├── benchmark.py            # Benchmark Pure Python heapq vs. C++17
│   └── visualize.py            # Sinh toàn bộ 5 biểu đồ không gian độ phân giải cao
├── dashboard/
│   └── app.py                  # Interactive Web App (Streamlit) khám phá Isochrone trực tiếp
├── assets/                     # 5 biểu đồ xuất bản cho README
├── results/                    # Dữ liệu nút, cạnh, Voronoi, đường cong tối ưu (CSV/JSON)
├── Makefile
└── requirements.txt
```

---

## 🚀 Hướng dẫn Cài đặt & Chạy thử

### 1. Clone repository
```bash
git clone https://github.com/TendoJakarta249/urban-graph-optimizer.git
cd urban-graph-optimizer
```

### 2. Biên dịch & chạy lõi C++17
```bash
g++ -std=c++17 -O3 -Icpp/include cpp/src/main.cpp -o bin/ugo_engine
./bin/ugo_engine --k 8 --max-k 15 --bench-runs 200
```

### 3. Chạy Benchmark & Vẽ lại toàn bộ biểu đồ
```bash
pip install -r requirements.txt
python python/benchmark.py
python python/visualize.py
```

### 4. Mở Dashboard tương tác (Streamlit)
```bash
streamlit run dashboard/app.py
```

---

## 📄 License
Dự án được phát hành theo giấy phép **MIT License** — xem chi tiết tại file [LICENSE](LICENSE).
