# [VCM25] VN30 Portfolio Optimization via Behavioral Clustering & Markowitz Mean-Variance

> **Giải quyết bẫy *"đa dạng hóa ngây thơ"* và nhiễu ước lượng ma trận hiệp phương sai của mô hình Markowitz truyền thống trên rổ VN30 bằng Phân cụm Hành vi Đa chiều (Kịch bản lai F5) và Kiểm định Cuốn chiếu Rolling Out-of-Sample (500d / 20d).**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-SLSQP-8CAAE6?logo=scipy&logoColor=white)
![vnstock](https://img.shields.io/badge/Data-vnstock%20%26%20yFinance-009688)
![uv](https://img.shields.io/badge/Env-uv%20%7C%20hatchling-DE5FE9)
![Jupyter](https://img.shields.io/badge/Notebooks-JupyterLab-F37626?logo=jupyter&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest%2010%2F10%20Passed-0A9EDC?logo=pytest&logoColor=white)

<p align="center">
  <img src="outputs/figures/rolling_backtest_equity_curves.png" alt="Rolling Out-of-Sample Equity Curves (500d/20d)" width="88%" />
</p>

---

## C1 — System Context (Bối cảnh Nghiên cứu & Bài toán Tài chính Định lượng)

### Bài toán & Tư duy Nghiên cứu Định lượng
Khi áp dụng trực tiếp lý thuyết **Markowitz Mean-Variance** lên toàn bộ rổ 30 cổ phiếu **VN30** trên sàn HOSE giai đoạn **01/01/2020 – 30/11/2025** (**43.932 quan sát thô**, sau tiền xử lý loại `SSB` còn **29 mã** đồng bộ trên **1.436 ngày giao dịch**), mô hình gặp hai nút thắt cố hữu:
1. **Tương quan nội bộ cao & Rủi ro tập trung ngành:** Các cổ phiếu đầu tàu (đặc biệt nhóm Ngân hàng và Bất động sản chiếm tỷ trọng lớn) có mức tương quan chéo cao (`~0.40–0.42`), khiến việc nắm giữ nhiều mã cùng nhóm không mang lại lợi ích đa dạng hóa thực chất.
2. **Nhạy cảm với sai số ước lượng (*Estimation Error*) qua 3 chu kỳ thị trường:** Dữ liệu giai đoạn 2020–2025 trải qua 3 pha biến động mạnh — tăng trưởng (2020–2022), suy thoái/điều chỉnh (2022–2023), và phục hồi phân hóa (2023–2025). Tối ưu hóa tĩnh (*In-sample*) trên toàn bộ lịch sử dễ gây quá khớp (*overfitting*) và suy giảm hiệu quả khi kiểm định ngoài mẫu (*Out-of-sample*).

**Hướng giải quyết của VCM25:** Kết hợp quy trình **KDD (Knowledge Discovery in Databases)** với **Phân cụm Hành vi Không giám sát** (K-Means & Hierarchical Clustering — Ward linkage) trên 5 không gian đặc trưng (`F1`–`F5`) để nhận diện các nhóm cổ phiếu đồng biến, làm nền tảng cho **Tối ưu hóa Danh mục Markowitz** (`w >= 0`, `sum(w) = 1`) và kiểm định thực tế qua **Rolling Out-of-Sample Backtest (500 ngày ước lượng / 20 ngày tái cân bằng)**.

```mermaid
flowchart TB
    User["Chuyên viên Phân tích Định lượng / Nhà đầu tư<br/>(Thiết lập cấu hình YAML, chạy thực nghiệm & đánh giá)"]
    MarketAPI["Nguồn Dữ liệu Thị trường<br/>(vnstock API & yFinance: OHLCV VN30, VN-Index, VN30-Index)"]
    System["VCM25 Quantitative Research Pipeline<br/>(KDD Preprocessing -> Clustering F1-F5 -> Markowitz -> Rolling Backtest)"]
    Artifacts["Hệ thống Lưu trữ & Báo cáo<br/>(CSV Tables, 300 DPI Figures, Jupyter Notebooks, Docs)"]

    User -->|"Cấu hình tham số (configs/*.yaml) & Thực thi"| System
    MarketAPI -->|"Dữ liệu giá lịch sử (43,932 quan sát thô)"| System
    System -->|"Xuất tỷ trọng, nhãn cụm, chỉ số Sharpe/MDD & đồ thị"| Artifacts
    Artifacts -->|"Trực quan hóa & Kiểm chứng định lượng"| User
```

---

## C2 — Containers (Kiến trúc Dữ liệu & Các Khối Thực thi KDD)

Dự án được tổ chức theo kiến trúc **`src-layout` chuẩn Quantitative Research** kết hợp **Interactive KDD Storytelling Notebooks**: tách bạch hoàn toàn dữ liệu theo vòng đời KDD (`data/`), siêu tham số (`configs/`), lõi thư viện tính toán (`src/vcm25/`), script tái lập (`experiments/`), notebook trình bày (`notebooks/`), kiểm thử tự động (`tests/`), và sản phẩm đầu ra (`outputs/`).

```mermaid
flowchart LR
    subgraph Storage["1. Data Lake / Storage Tier (data/)"]
        Raw["data/raw/<br/>vn30_stock_data.csv<br/>VNIndex_VN30Index_data.csv"]
        Proc["data/processed/<br/>clean_ohlcv.csv<br/>return_matrix_clean.csv<br/>cov_matrix.csv, corr_matrix.csv"]
        Feat["data/features/<br/>F1..F5_*.csv (29 tickers)"]
        Raw --> Proc --> Feat
    end

    subgraph Core["2. Core Quant Library (src/vcm25/ & configs/)"]
        Cfg["configs/*.yaml"]
        Pkg["vcm25 package<br/>(contracts, data_loader, preprocessing,<br/>features, clustering, optimization,<br/>backtesting, visualizer)"]
        Cfg --> Pkg
    end

    subgraph Execution["3. Notebooks & Reproducible Scripts"]
        Exp["experiments/<br/>run_data_pipeline.py<br/>run_clustering_benchmark.py<br/>run_portfolio_backtest.py"]
        Nbs["notebooks/<br/>01..05_*.ipynb"]
    end

    subgraph Artifacts["4. Research Artifacts & Verification"]
        Out["outputs/<br/>tables/*.csv & figures/*.png (300 DPI)"]
        Docs["docs/ (Specs, Reports, Logs)"]
        Tests["tests/ (pytest unit & integration)"]
    end

    Storage <--> Core
    Core --> Execution
    Execution --> Out
    Core --> Tests
    Out --> Docs
```

| Khối (Container) | Đường dẫn Thực tế | Vai trò & Công nghệ | Đầu vào / Đầu ra |
| :--- | :--- | :--- | :--- |
| **Configuration Tier** | `configs/` | Lưu trữ siêu tham số tách rời khỏi mã nguồn (`YAML` + `PyYAML`) | Đầu vào cho `src/vcm25/` và `experiments/` |
| **Data Lake Tier** | `data/` | Quản lý dữ liệu theo 3 tầng KDD: `raw/` $\rightarrow$ `processed/` $\rightarrow$ `features/` (`CSV`) | `43,932` dòng thô $\rightarrow$ `41,644` dòng sạch (`29` mã) |
| **Core Quant Library** | `src/vcm25/` | Thư viện Python đóng gói chuẩn `hatchling` (`pandas`, `numpy`, `scikit-learn`, `scipy`) | Cung cấp API thuần túy, có type hints & docstrings |
| **Experiments Runner** | `experiments/` | 3 script CLI tái lập toàn bộ pipeline từ đầu đến cuối | Sinh bảng CSV & biểu đồ 300 DPI vào `outputs/` |
| **KDD Notebooks** | `notebooks/` | 5 notebook trình bày mạch lạc theo quy trình KDD gọi trực tiếp `vcm25` | Trực quan hóa từng pha phân tích |
| **Verification Suite** | `tests/` | Kiểm thử tự động bằng `pytest` (`unit/` + `integration/`) | Xác thực schema, ràng buộc Markowitz & zero look-ahead |
| **Artifacts & Docs** | `outputs/`, `docs/` | Lưu bảng đối chứng, 32 biểu đồ `.png` và hệ thống tài liệu đặc tả | Báo cáo, đồ thị 300 DPI, log thực nghiệm |

---

## C3 — Components (Quy trình 7 Tầng & Đấu trường 5 Kịch bản F1–F5)

### Quy trình Thực thi 7 Tầng (Ánh xạ Mã nguồn Thực tế)

| Tầng | Giai đoạn KDD | Module Lõi (`src/vcm25/`) | Script / Notebook Thực thi |
| :---: | :--- | :--- | :--- |
| **1** | Thu thập dữ liệu (`vnstock` & `yFinance`) | `data_loader.py` | `notebooks/01_data_collection_and_eda.ipynb` |
| **2** | Khám phá dữ liệu qua 3 chu kỳ thị trường | `data_loader.py`, `visualizer.py` | `notebooks/01_data_collection_and_eda.ipynb` |
| **3** | Tiền xử lý (loại `SSB`, kiểm tra OHLC, log return) | `preprocessing.py`, `contracts.py` | `experiments/run_data_pipeline.py`, `notebooks/02_preprocessing_and_features.ipynb` |
| **4** | Kỹ thuật Đặc trưng (`F1`–`F5`) | `features.py` | `experiments/run_data_pipeline.py`, `notebooks/02_preprocessing_and_features.ipynb` |
| **5** | Phân cụm Hành vi (`K-Means`, `Ward`, `PCA`, `Silhouette`) | `clustering.py`, `visualizer.py` | `experiments/run_clustering_benchmark.py`, `notebooks/03_behavioral_clustering_f5.ipynb` |
| **6** | Tối ưu hóa Markowitz (`GMV`, `Max Sharpe`, `1/N`) | `optimization.py`, `contracts.py` | `experiments/run_portfolio_backtest.py`, `notebooks/04_markowitz_optimization.ipynb` |
| **7** | Kiểm định Rolling Out-of-Sample (`500d / 20d`) | `backtesting.py`, `visualizer.py` | `experiments/run_portfolio_backtest.py`, `notebooks/05_rolling_out_of_sample_backtest.ipynb` |

```mermaid
flowchart LR
    DL["data_loader.py<br/>(YAML & CSV/vnstock)"] --> PP["preprocessing.py<br/>(Clean 29 tickers, Log Return, Cov/Corr)"]
    PP --> CT["contracts.py<br/>(Schema Validation)"]
    CT --> FE["features.py<br/>(F1–F5 Feature Engineering)"]
    FE --> CL["clustering.py<br/>(StandardScaler, K-Means, Ward, PCA)"]
    PP --> OP["optimization.py<br/>(SLSQP: GMV, Max Sharpe, 1/N)"]
    CL -->|"Nhãn cụm & Cluster Caps"| OP
    OP --> BT["backtesting.py<br/>(Static & Rolling 500d/20d)"]
    CL --> VZ["visualizer.py<br/>(300 DPI PNGs)"]
    BT --> VZ
```

### Bảng Đối chứng 5 Kịch bản Phân cụm (F1 – F5)

Kết quả thực nghiệm từ [clustering_benchmark_f1_f5.csv](outputs/tables/clustering_benchmark_f1_f5.csv) và [f5_clusters_k4.csv](outputs/tables/f5_clusters_k4.csv) trên **29 mã VN30**:

| Kịch bản | Tên & Tệp Dữ liệu | Đặc trưng Đầu vào | Best $k$ (Silhouette) | $k = 4$ Silhouette | Nhận xét Định lượng |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **F1** | **Risk–Return Profile**<br/>`F1_RiskReturn_Features.csv` | `Ann_Return`, `Ann_Volatility`, `Sharpe_Ratio`, `Max_Drawdown`, `Downside_Risk` | `3` (`0.3565`) | `0.3191` | Phản ánh tốt hiệu suất tổng thể nhưng thiếu thông tin đồng biến liên tài sản |
| **F2** | **Systematic Risk Focus**<br/>`F2_Volatility_Beta_Features.csv` | `Volatility`, `Beta` | `5` (`0.4843`) | `0.4570` | Tách biệt tốt độ nhạy thị trường nhưng bỏ qua lợi suất kỳ vọng |
| **F3** | **Correlation Structure**<br/>`F3_KMean_Features.csv`, `F3_Distance_Matrix_Features.csv` | Ma trận tương quan Pearson $29 \times 29$ & ma trận khoảng cách | `2` (`0.2841`) | `0.2355` | Dễ bị hiệu ứng đa chiều làm giảm độ tách biệt khi tăng $k$ |
| **F4** | **Technical Behavior**<br/>`F4_Technical_Features.csv` | `Trend_Bias`, `RSI`, `BB_Width`, `Norm_ATR` | `2` (`0.6875`) | `0.3331` | Chỉ báo kỹ thuật ngắn hạn nhạy nhiễu; không đại diện cấu trúc dài hạn |
| **F5** | **Hybrid Approach (Tối ưu)**<br/>`F5_Combined_Features.csv` | `Return`, `Volatility`, `Beta`, `Avg_Correlation` | `2` (`0.3967`) | **`0.3850`** | **Cân bằng cả 4 chiều rủi ro–lợi suất–hệ thống–tương quan; $k=4$ tách rõ cấu trúc `12 – 4 – 6 – 7` mã** |

### Kết quả Tối ưu hóa Markowitz & Rolling Out-of-Sample Backtest (`500d / 20d`)

Thiết lập bài toán quy hoạch lồi với ràng buộc không bán khống ($w_i \ge 0$) và đầu tư toàn phần ($\sum w_i = 1$), kiểm định cuốn chiếu với cửa sổ ước lượng **500 ngày giao dịch** và chu kỳ tái cân bằng **20 ngày giao dịch** ([rolling_backtest_metrics.csv](outputs/tables/rolling_backtest_metrics.csv)):

| Chiến lược / Chỉ số | Annual Return | Annual Volatility | Sharpe Ratio | Max Drawdown | Downside Risk | Cumulative Return |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Max Sharpe Aggressive** | **13.19%** | 27.33% | **0.4825** | -47.86% | 21.23% | **+61.85%** |
| **Equal-Weight (1/N)** | 5.25% | 21.79% | 0.2408 | -40.84% | 19.19% | +21.11% |
| **VN30-Index (Benchmark)** | 4.91% | 21.16% | 0.2320 | -41.89% | 18.15% | +19.63% |
| **VN-Index (Benchmark)** | 1.66% | 19.83% | 0.0835 | -40.19% | 17.44% | +6.23% |
| **GMV Defensive** | -0.11% | **16.69%** | -0.0063 | **-32.51%** | **12.90%** | -0.38% |

> **Nhận định chính:** Trong kiểm định *Out-of-sample* `500d/20d`, **GMV Defensive** kiểm soát rủi ro tốt nhất (độ biến động thấp nhất `16.69%`, Max Drawdown nhỏ nhất `-32.51%`), trong khi **Max Sharpe Aggressive** đạt Sharpe Ratio cao nhất (`0.4825`, gấp đôi `Equal-Weight 1/N` và `VN30-Index`).

---

## C4 — Code, Worktree & Hướng dẫn Tái lập (Implementation & Reproducibility)

### 1. Cây Thư mục Thực tế (Worktree)

```text
.
├── .agent/                                 # Ngữ cảnh & quy chuẩn cho AI Coding Agent
│   ├── architecture/ADR-001-f5-and-rolling-backtest.md
│   └── coding_standards/quant-coding-standards.md
├── configs/                                # Siêu tham số tách biệt khỏi mã nguồn
│   ├── data_config.yaml                    # Universe 29 mã (loại SSB), mốc 2020-2025
│   ├── clustering_scenarios.yaml           # Cấu hình F1–F5, K-Means & Ward (k=4)
│   └── backtest_config.yaml                # Markowitz & Rolling Backtest (500d/20d)
├── data/                                   # Vòng đời dữ liệu KDD
│   ├── raw/                                # vn30_stock_data.csv, VNIndex_VN30Index_data.csv, archive_vn100/
│   ├── processed/                          # clean_ohlcv.csv, return_matrix_clean.csv, cov/corr/distance_matrix.csv
│   └── features/                           # F1_RiskReturn .. F5_Combined_Features.csv
├── src/vcm25/                              # Lõi thư viện Python (src-layout)
│   ├── __init__.py
│   ├── contracts.py                        # Kiểm soát schema & ràng buộc tỷ trọng
│   ├── data_loader.py                      # Nạp YAML, CSV & tải dữ liệu vnstock
│   ├── preprocessing.py                    # Làm sạch OHLCV, log return, cov/corr/distance
│   ├── features.py                         # Tính đặc trưng F1–F5
│   ├── clustering.py                       # StandardScaler, K-Means, Ward, PCA, Silhouette
│   ├── optimization.py                     # Bộ giải Markowitz (GMV, Max Sharpe, Target Return, 1/N)
│   ├── backtesting.py                      # Engine Static & Rolling Out-of-Sample (500d/20d)
│   └── visualizer.py                       # Xuất biểu đồ chuẩn 300 DPI
├── experiments/                            # Script điều phối thực nghiệm tái lập
│   ├── run_data_pipeline.py                # Tiền xử lý -> data/processed/ & data/features/
│   ├── run_clustering_benchmark.py         # Đối chứng F1–F5 -> outputs/tables/ & outputs/figures/
│   └── run_portfolio_backtest.py           # Markowitz & Rolling Backtest -> outputs/
├── notebooks/                              # 5 Notebook chuẩn KDD gọi trực tiếp vcm25
│   ├── 01_data_collection_and_eda.ipynb
│   ├── 02_preprocessing_and_features.ipynb
│   ├── 03_behavioral_clustering_f5.ipynb
│   ├── 04_markowitz_optimization.ipynb
│   └── 05_rolling_out_of_sample_backtest.ipynb
├── tests/                                  # Bộ kiểm thử tự động Pytest
│   ├── unit/                               # test_features.py, test_clustering.py, test_optimization.py
│   └── integration/                        # test_rolling_pipeline.py
├── docs/                                   # Tài liệu đặc tả, báo cáo & nhật ký
│   ├── 00_project_specification.md
│   ├── 01_kdd_and_data_methodology.md
│   ├── 02_feature_and_clustering_spec.md
│   ├── 03_markowitz_and_backtest_spec.md
│   ├── dev-logs/TEMPLATE-daily-log.md
│   ├── reports/                            # eda_report_v1.md, eda_after_preprocess_v1.md, final_report_v1.md
│   └── thesis/
├── outputs/                                # Sản phẩm sinh ra từ thực nghiệm
│   ├── tables/                             # clustering_benchmark_f1_f5.csv, f5_clusters_k4.csv, rolling_backtest_metrics.csv...
│   └── figures/                            # 32 biểu đồ PNG chuẩn hóa tên snake_case
├── AGENTS.md                               # Quy tắc vận hành repo & TaskID VCM25
├── pyproject.toml                          # Cấu hình package vcm25 (Python >=3.11,<3.12)
├── requirements.txt                        # Danh sách phụ thuộc đồng bộ cho pip
└── uv.lock                                 # Khóa phiên bản môi trường uv
```

### 2. Hướng dẫn Cài đặt & Tái lập Thực nghiệm (Quickstart)

**Bước 1: Clone repository và cài đặt môi trường**
```bash
git clone https://github.com/Duy-DS/vn30-clustering-markowitz-portfolio.git
cd vn30-clustering-markowitz-portfolio

# Cách 1: Sử dụng uv (khuyên dùng)
uv sync --extra dev
uv pip install -e .

# Cách 2: Sử dụng pip
python -m venv .venv
.venv\Scripts\activate      # Windows (hoặc source .venv/bin/activate trên Linux/macOS)
pip install -r requirements.txt
pip install -e .
```

**Bước 2: Chạy bộ kiểm thử tự động (`pytest`)**
```bash
pytest -v
```

**Bước 3: Tái lập toàn bộ thực nghiệm qua CLI (`experiments/`)**
```bash
python experiments/run_data_pipeline.py
python experiments/run_clustering_benchmark.py
python experiments/run_portfolio_backtest.py
```

**Bước 4: Khám phá tương tác qua chuỗi Notebook KDD (`notebooks/`)**
Mở JupyterLab (`jupyter lab`) và chạy tuần tự từ `01_data_collection_and_eda.ipynb` $\rightarrow$ `02_preprocessing_and_features.ipynb` $\rightarrow$ `03_behavioral_clustering_f5.ipynb` $\rightarrow$ `04_markowitz_optimization.ipynb` $\rightarrow$ `05_rolling_out_of_sample_backtest.ipynb`.

### 3. Danh mục Trực quan hóa Chính (Key Visuals)

| Biểu đồ | Mô tả | Tệp thực tế |
| :--- | :--- | :--- |
| **Tăng trưởng tích lũy VN30 (2020–2025)** | Diễn biến 3 chu kỳ thị trường của rổ VN30 | [vn30_cumulative_growth_2020_2025.png](outputs/figures/vn30_cumulative_growth_2020_2025.png) |
| **Ma trận Tương quan VN30** | Heatmap tương quan Pearson giữa 29 mã | [vn30_correlation_heatmap.png](outputs/figures/vn30_correlation_heatmap.png) |
| **Phân cụm 3D PCA (F5, k=4)** | Không gian phân cụm 4 nhóm trên F5 | [f5_3d_clusters_pca.png](outputs/figures/f5_3d_clusters_pca.png) |
| **Dendrogram Hierarchical (Ward)** | Cây phân cấp khoảng cách giữa 29 mã trên F5 | [f5_ward_dendrogram_generated.png](outputs/figures/f5_ward_dendrogram_generated.png) |
| **Đường cong NAV Rolling Backtest** | Hiệu quả Out-of-Sample (`500d/20d`) so với `1/N`, `VNINDEX`, `VN30` | [rolling_backtest_equity_curves.png](outputs/figures/rolling_backtest_equity_curves.png) |

<p align="center">
  <img src="outputs/figures/f5_3d_clusters_pca.png" alt="F5 3D PCA Clustering" width="48%" />
  <img src="outputs/figures/vn30_correlation_heatmap.png" alt="VN30 Correlation Heatmap" width="48%" />
</p>

---

## Tài liệu Chuyên sâu & Ghi nhận Đóng góp (Documentation Map & Credits)

### Bản đồ Tài liệu (`docs/`)
- [docs/KNOWLEDGE_MAP.md](docs/KNOWLEDGE_MAP.md): **Bản đồ Tri thức & Kiến trúc Sống động** (Sơ đồ Mermaid tương tác toàn repo, lộ trình đọc theo vai trò & ma trận liên kết chéo).
- [docs/00_project_specification.md](docs/00_project_specification.md): Tài liệu đặc tả khởi đầu dự án (*Project Charter*).
- [docs/01_kdd_and_data_methodology.md](docs/01_kdd_and_data_methodology.md): Đặc tả dữ liệu 43.932 quan sát, quy tắc loại `SSB` & giả định *Survivorship Bias*.
- [docs/02_feature_and_clustering_spec.md](docs/02_feature_and_clustering_spec.md): Đặc tả 5 kịch bản `F1`–`F5` và phân tích 4 cụm trên `F5`.
- [docs/03_markowitz_and_backtest_spec.md](docs/03_markowitz_and_backtest_spec.md): Cơ sở toán học Markowitz & giao thức Rolling Backtest (`500d/20d`).
- [docs/reports/final_report_v1.md](docs/reports/final_report_v1.md), [docs/reports/eda_report_v1.md](docs/reports/eda_report_v1.md), [docs/reports/eda_after_preprocess_v1.md](docs/reports/eda_after_preprocess_v1.md): Hệ thống báo cáo tổng hợp và phân tích khám phá phiên bản v1.

### Thông tin Học phần & Nhóm Thực hiện
- **Đơn vị:** Khoa Công nghệ Thông tin — Trường Đại học Sài Gòn (SGU), Đồ án môn học **Khai phá dữ liệu (2025)**.
- **Giảng viên hướng dẫn:** TS. Đỗ Như Tài.
- **Nhóm thực hiện:**

| Thành viên | Vai trò | Đóng góp chính |
| :--- | :--- | :--- |
| **Nguyễn Công Trí** | Nhóm trưởng | Định hướng kiến trúc nghiên cứu, phân tích định lượng Markowitz & tổng hợp báo cáo |
| **Nguyễn Tấn Duy** | Thành viên | Thu thập & tiền xử lý dữ liệu VN30/VN-Index, thiết kế đặc trưng `F1`–`F5`, tái cấu trúc `vcm25` & Backtest |
| **Nguyễn Thành Đạt** | Thành viên | Thực nghiệm phân cụm K-Means / Hierarchical, trực quan hóa & đánh giá chỉ số |
