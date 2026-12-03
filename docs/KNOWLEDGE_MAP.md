# VCM25 — Bản đồ Tri thức & Kiến trúc Sống động (`KNOWLEDGE_MAP.md`)

> **Tài liệu điều hướng trung tâm (Single Source of Truth)** của dự án **VCM25** (*VN30 Portfolio Optimization via Behavioral Clustering & Markowitz Mean-Variance*), thiết kế theo nguyên lý **Top-Down Progressive Disclosure** (Tổng quan Mạng lưới $\rightarrow$ Lộ trình theo Vai trò $\rightarrow$ Giải phẫu 3 Cấp $\rightarrow$ Ma trận Kiểm kê Toàn phần).

---

## Phần 1: Sơ đồ Mạng lưới Tri thức Tương tác (Interactive Neural Knowledge Graph)

Sơ đồ dưới đây mô tả luồng chuyển hóa dữ liệu xuyên suốt **7 Tầng KDD** của VCM25. Nhấp vào từng nút (node) để mở trực tiếp tệp mã nguồn, cấu hình, notebook, kiểm thử hoặc tài liệu tương ứng.

```mermaid
flowchart TB
    subgraph CFG["Tầng Cấu hình & Quản trị"]
        C_DATA["configs/data_config.yaml<br/>29 mã (loại SSB), 2020–2025"]
        C_CLUST["configs/clustering_scenarios.yaml<br/>F1–F5, K-Means & Ward (k=4)"]
        C_BT["configs/backtest_config.yaml<br/>Markowitz & Rolling 500d/20d"]
        G_AGENTS["AGENTS.md<br/>Quy tắc Repo, TaskID & Guardrails"]
        G_ADR[".agent/architecture/ADR-001<br/>Quyết định F5 & Rolling 500d/20d"]
    end

    subgraph DATA["Tầng Dữ liệu KDD (data/)"]
        D_RAW["data/raw/vn30_stock_data.csv<br/>43,932 quan sát thô (30 mã)"]
        D_IDX["data/raw/VNIndex_VN30Index_data.csv<br/>2,952 dòng chỉ số chuẩn"]
        D_PROC["data/processed/return_matrix_clean.csv<br/>29 mã × 1,435 phiên sạch"]
        D_FEAT["data/features/F5_Combined_Features.csv<br/>29 mã × 4 chiều (F1–F5)"]
    end

    subgraph CORE["Lõi Thư viện Định lượng (src/vcm25/)"]
        M_DL["data_loader.py<br/>Nạp YAML, CSV & vnstock"]
        M_PP["preprocessing.py<br/>Loại SSB, Log Return, Cov/Corr/Dist"]
        M_CT["contracts.py<br/>Kiểm soát Schema & Ràng buộc w"]
        M_FE["features.py<br/>Tính đặc trưng F1–F5"]
        M_CL["clustering.py<br/>Z-Score, K-Means, Ward, PCA"]
        M_OP["optimization.py<br/>SLSQP: GMV, Max Sharpe, 1/N"]
        M_BT["backtesting.py<br/>Static & Rolling 500d/20d"]
        M_VZ["visualizer.py<br/>Xuất biểu đồ 300 DPI"]
    end

    subgraph EXEC["Chuỗi Thực nghiệm (notebooks/ & experiments/)"]
        N1["01_data_collection_and_eda.ipynb"]
        N2["02_preprocessing_and_features.ipynb"]
        N3["03_behavioral_clustering_f5.ipynb"]
        N4["04_markowitz_optimization.ipynb"]
        N5["05_rolling_out_of_sample_backtest.ipynb"]
        E1["experiments/run_data_pipeline.py"]
        E2["experiments/run_clustering_benchmark.py"]
        E3["experiments/run_portfolio_backtest.py"]
    end

    subgraph VERIFY["Hàng rào An toàn & Đầu ra (tests/, outputs/, docs/)"]
        T_FE["tests/unit/test_features.py<br/>Schema & No Look-Ahead"]
        T_CL["tests/unit/test_clustering.py<br/>F5 (k=4, 29 mã) & PCA"]
        T_OP["tests/unit/test_optimization.py<br/>sum(w)=1, w>=0, Cluster Caps"]
        T_BT["tests/integration/test_rolling_pipeline.py<br/>Luồng Rolling 500d/20d"]
        O_TBL["outputs/tables/rolling_backtest_metrics.csv"]
        O_FIG["outputs/figures/rolling_backtest_equity_curves.png"]
        DOC_SPEC["docs/00_project_specification.md"]
    end

    C_DATA --> M_DL
    C_CLUST --> M_CL
    C_BT --> M_BT
    D_RAW --> M_DL --> M_PP --> D_PROC
    D_IDX --> M_DL
    M_PP --> M_CT --> M_FE --> D_FEAT
    D_FEAT --> M_CL --> M_OP
    D_PROC --> M_OP --> M_BT
    M_CL --> M_VZ
    M_BT --> M_VZ

    M_DL --> N1
    M_PP --> N2
    M_FE --> N2
    M_CL --> N3
    M_OP --> N4
    M_BT --> N5

    E1 --> D_PROC
    E1 --> D_FEAT
    E2 --> O_TBL
    E3 --> O_TBL
    E3 --> O_FIG

    M_FE --> T_FE
    M_CL --> T_CL
    M_OP --> T_OP
    M_BT --> T_BT

    click C_DATA "../configs/data_config.yaml" "Mở cấu hình dữ liệu VN30"
    click C_CLUST "../configs/clustering_scenarios.yaml" "Mở cấu hình phân cụm F1-F5"
    click C_BT "../configs/backtest_config.yaml" "Mở cấu hình Markowitz & Rolling Backtest"
    click G_AGENTS "../AGENTS.md" "Mở quy tắc vận hành repository VCM25"
    click G_ADR "../.agent/architecture/ADR-001-f5-and-rolling-backtest.md" "Mở ADR-001 chọn F5 và Rolling 500d/20d"

    click D_RAW "../data/raw/vn30_stock_data.csv" "Mở dữ liệu OHLCV thô VN30"
    click D_IDX "../data/raw/VNIndex_VN30Index_data.csv" "Mở dữ liệu chỉ số VNINDEX & VN30"
    click D_PROC "../data/processed/return_matrix_clean.csv" "Mở ma trận lợi suất sạch 29 mã"
    click D_FEAT "../data/features/F5_Combined_Features.csv" "Mở bảng đặc trưng tối ưu F5"

    click M_DL "../src/vcm25/data_loader.py" "Mở module data_loader.py"
    click M_PP "../src/vcm25/preprocessing.py" "Mở module preprocessing.py"
    click M_CT "../src/vcm25/contracts.py" "Mở module contracts.py"
    click M_FE "../src/vcm25/features.py" "Mở module features.py"
    click M_CL "../src/vcm25/clustering.py" "Mở module clustering.py"
    click M_OP "../src/vcm25/optimization.py" "Mở module optimization.py"
    click M_BT "../src/vcm25/backtesting.py" "Mở module backtesting.py"
    click M_VZ "../src/vcm25/visualizer.py" "Mở module visualizer.py"

    click N1 "../notebooks/01_data_collection_and_eda.ipynb" "Mở Notebook 01: Thu thập & EDA"
    click N2 "../notebooks/02_preprocessing_and_features.ipynb" "Mở Notebook 02: Tiền xử lý & F1-F5"
    click N3 "../notebooks/03_behavioral_clustering_f5.ipynb" "Mở Notebook 03: Phân cụm F5 (k=4)"
    click N4 "../notebooks/04_markowitz_optimization.ipynb" "Mở Notebook 04: Tối ưu Markowitz"
    click N5 "../notebooks/05_rolling_out_of_sample_backtest.ipynb" "Mở Notebook 05: Rolling Backtest"

    click E1 "../experiments/run_data_pipeline.py" "Mở script chạy pipeline dữ liệu"
    click E2 "../experiments/run_clustering_benchmark.py" "Mở script đối chứng phân cụm F1-F5"
    click E3 "../experiments/run_portfolio_backtest.py" "Mở script chạy Rolling Backtest"

    click T_FE "../tests/unit/test_features.py" "Mở unit test đặc trưng & no look-ahead"
    click T_CL "../tests/unit/test_clustering.py" "Mở unit test phân cụm F5"
    click T_OP "../tests/unit/test_optimization.py" "Mở unit test ràng buộc Markowitz"
    click T_BT "../tests/integration/test_rolling_pipeline.py" "Mở integration test Rolling 500d/20d"

    click O_TBL "../outputs/tables/rolling_backtest_metrics.csv" "Mở bảng chỉ số Rolling Backtest"
    click O_FIG "../outputs/figures/rolling_backtest_equity_curves.png" "Mở biểu đồ đường cong NAV Rolling Backtest"
    click DOC_SPEC "../docs/00_project_specification.md" "Mở tài liệu đặc tả dự án"
```

---

## Phần 2: Lộ trình Đọc Hiểu Theo Vai trò (Role-Based Reading Paths)

Tùy theo mục tiêu làm việc với repository **VCM25**, hãy đi theo lộ trình khuyến nghị sau:

| Vai trò | Mục tiêu chính | Thứ tự Đọc & Kiểm chứng |
| :--- | :--- | :--- |
| **Quantitative Researcher / Data Scientist** | Nắm rõ giả định tài chính, công thức đặc trưng `F1`–`F5`, phân cụm `F5 (k=4)` và kết quả Rolling `500d/20d` | 1. [00_project_specification.md](./00_project_specification.md)<br/>2. [02_feature_and_clustering_spec.md](./02_feature_and_clustering_spec.md) & [03_markowitz_and_backtest_spec.md](./03_markowitz_and_backtest_spec.md)<br/>3. [03_behavioral_clustering_f5.ipynb](../notebooks/03_behavioral_clustering_f5.ipynb) $\rightarrow$ [05_rolling_out_of_sample_backtest.ipynb](../notebooks/05_rolling_out_of_sample_backtest.ipynb)<br/>4. Đối chiếu số liệu tại [clustering_benchmark_f1_f5.csv](../outputs/tables/clustering_benchmark_f1_f5.csv) và [rolling_backtest_metrics.csv](../outputs/tables/rolling_backtest_metrics.csv) |
| **Software Engineer / Code Reviewer** | Kiểm tra kiến trúc `src-layout`, tách cấu hình YAML, hợp đồng dữ liệu và độ phủ `pytest` | 1. [AGENTS.md](../AGENTS.md) & [quant-coding-standards.md](../.agent/coding_standards/quant-coding-standards.md)<br/>2. [pyproject.toml](../pyproject.toml) & `configs/*.yaml`<br/>3. [contracts.py](../src/vcm25/contracts.py) $\rightarrow$ [optimization.py](../src/vcm25/optimization.py) $\rightarrow$ [backtesting.py](../src/vcm25/backtesting.py)<br/>4. Chạy `pytest -v` trên `tests/unit/` và `tests/integration/` |
| **Stakeholder / Giảng viên Hướng dẫn** | Đánh giá nhanh bài toán, kiến trúc C4, trực quan hóa kết quả và báo cáo tổng hợp | 1. [README.md](../README.md) (Tổng quan C4 Model & Key Visuals)<br/>2. [rolling_backtest_equity_curves.png](../outputs/figures/rolling_backtest_equity_curves.png) & [f5_3d_clusters_pca.png](../outputs/figures/f5_3d_clusters_pca.png)<br/>3. [final_report_v1.md](./reports/final_report_v1.md) |

---

## Phần 3: Giải phẫu Chi tiết 3 Cấp (3-Tier Deep Dive)

### Cấp 1: Tầng Dữ liệu & Cấu hình (`data/`, `configs/`)

- **Cấu hình tách biệt (`configs/`):**
  - [data_config.yaml](../configs/data_config.yaml): Khai báo rổ `VN30` (HOSE), khung thời gian `2020-01-01` $\rightarrow$ `2025-11-30`, loại bỏ `SSB`, giữ **29 mã hoạt động**, quy ước `trading_days_per_year: 252`.
  - [clustering_scenarios.yaml](../configs/clustering_scenarios.yaml): Khai báo `random_state: 42`, `scaler: StandardScaler`, `optimal_scenario: F5`, `optimal_k: 4`, dải `k=[2..9]` cho K-Means và `linkage_method: ward` cho Hierarchical.
  - [backtest_config.yaml](../configs/backtest_config.yaml): Ràng buộc `long_only: true`, `sum_weights: 1.0`, `target_return_annual: 0.14`, `estimation_window_days: 500`, `rebalance_frequency_days: 20`, `transaction_cost_bps: 0.0`.
- **Vòng đời Dữ liệu (`data/`):**
  - `data/raw/`: `vn30_stock_data.csv` (`2,056,993` bytes), `VNIndex_VN30Index_data.csv` (`175,378` bytes), và `archive_vn100/` (lưu trữ 2 tệp thử nghiệm ngoài pipeline chính).
  - `data/processed/`: 9 tệp CSV sạch gồm `clean_ohlcv.csv`, `return_matrix_clean.csv` `(1435, 29)`, `cov_matrix.csv`, `corr_matrix.csv`, `distance_matrix.csv`, `ticker_clusters*.csv`, `portfolio_weights_*.csv`.
  - `data/features/`: 6 tệp đặc trưng cho 5 kịch bản `F1`–`F5` (`F1_RiskReturn_Features.csv` đến `F5_Combined_Features.csv`, mỗi tệp `29` dòng).

### Cấp 2: Lõi Thư viện Định lượng (`src/vcm25/`) & Cơ sở Toán học

| Module | Vai trò KDD | Hàm Chính & Hợp đồng Dữ liệu (I/O) | Công thức / Quy tắc Lõi |
| :--- | :--- | :--- | :--- |
| [contracts.py](../src/vcm25/contracts.py) | Tầng 3, 4, 6 | `validate_return_matrix`, `validate_square_matrix`, `validate_feature_table`, `validate_weights` | Kiểm tra không `NaN`/`inf`, đối xứng (`atol=1e-8`), $\sum w_i = 1, w_i \ge 0$ (`atol=1e-5`) |
| [data_loader.py](../src/vcm25/data_loader.py) | Tầng 1, 2 | `load_yaml_config`, `load_raw_ohlcv`, `load_benchmark_indices`, `load_return_matrix`, `load_feature_table`, `fetch_vnstock_ohlcv` | Đọc CSV chuẩn hóa `DatetimeIndex`, tải dữ liệu `vnstock` (`VCI`, `1D`) |
| [preprocessing.py](../src/vcm25/preprocessing.py) | Tầng 3 | `clean_ohlcv_data`, `build_price_matrix`, `compute_log_returns`, `compute_dependence_matrices` | Loại `SSB`, lọc `low <= min(open, close)`, $r_t = \ln(P_t/P_{t-1})$, $d_{ij} = \sqrt{2(1-\rho_{ij})}$ |
| [features.py](../src/vcm25/features.py) | Tầng 4 | `compute_f1_risk_return`, `compute_f2_volatility_beta`, `compute_f3_correlation_and_distance`, `compute_f4_technical_features`, `compute_f5_combined_features` | $\beta_i = \frac{\text{Cov}(r_i, r_m)}{\text{Var}(r_m)}$, `Avg_Correlation` $= \frac{1}{N-1}\sum_{j \ne i}\rho_{ij}$, F4 (`MA50, RSI14, BB20, ATR14`) |
| [clustering.py](../src/vcm25/clustering.py) | Tầng 5 | `scale_features`, `evaluate_kmeans_k_range`, `fit_kmeans_clusters`, `fit_hierarchical_clusters`, `project_pca` | Chuẩn hóa Z-score `StandardScaler`, K-Means (`random_state=42, n_init=10`), `ward` linkage, PCA |
| [optimization.py](../src/vcm25/optimization.py) | Tầng 6 | `equal_weight_portfolio`, `solve_gmv_portfolio`, `solve_target_return_portfolio`, `solve_max_sharpe_portfolio` | SLSQP với `bounds=(0,1)`, $\sum w_i = 1$, làm PSD $\Sigma$ (`eps=1e-8`), tùy chọn *Cluster Caps* |
| [backtesting.py](../src/vcm25/backtesting.py) | Tầng 7 | `compute_portfolio_metrics`, `run_static_backtest`, `run_rolling_backtest` | Chống look-ahead: `train = returns[t-500:t]`, `test = returns[t:t+20]` |
| [visualizer.py](../src/vcm25/visualizer.py) | Tầng 2, 5, 7 | `plot_elbow_and_silhouette`, `plot_pca_clusters_2d`, `plot_dendrogram`, `plot_equity_curves` | Xuất hình ảnh `dpi=300`, tên `snake_case` vào `outputs/figures/` |

### Cấp 3: Thực nghiệm, Notebooks & Hàng rào Kiểm thử (`experiments/`, `notebooks/`, `tests/`)

- **3 Script Điều phối CLI (`experiments/`):**
  - [run_data_pipeline.py](../experiments/run_data_pipeline.py): Tiền xử lý dữ liệu thô $\rightarrow$ `data/processed/` & `data/features/`.
  - [run_clustering_benchmark.py](../experiments/run_clustering_benchmark.py): Đối chứng 5 kịch bản `F1`–`F5`, xuất [clustering_benchmark_f1_f5.csv](../outputs/tables/clustering_benchmark_f1_f5.csv), [f5_clusters_k4.csv](../outputs/tables/f5_clusters_k4.csv) và 3 biểu đồ `f5_*_generated.png`.
  - [run_portfolio_backtest.py](../experiments/run_portfolio_backtest.py): Chạy Markowitz tĩnh & Rolling `500d/20d`, xuất [rolling_backtest_metrics.csv](../outputs/tables/rolling_backtest_metrics.csv) và [rolling_backtest_equity_curves.png](../outputs/figures/rolling_backtest_equity_curves.png).
- **5 Notebook Trình bày KDD (`notebooks/`):**
  - [01_data_collection_and_eda.ipynb](../notebooks/01_data_collection_and_eda.ipynb) $\rightarrow$ [02_preprocessing_and_features.ipynb](../notebooks/02_preprocessing_and_features.ipynb) $\rightarrow$ [03_behavioral_clustering_f5.ipynb](../notebooks/03_behavioral_clustering_f5.ipynb) $\rightarrow$ [04_markowitz_optimization.ipynb](../notebooks/04_markowitz_optimization.ipynb) $\rightarrow$ [05_rolling_out_of_sample_backtest.ipynb](../notebooks/05_rolling_out_of_sample_backtest.ipynb).
- **4 Tệp Kiểm thử Pytest (`tests/` — 10 test functions):**
  - [test_features.py](../tests/unit/test_features.py): `test_f5_columns_and_shape`, `test_f1_f2_f3_schemas`, `test_no_lookahead_in_window_features`.
  - [test_clustering.py](../tests/unit/test_clustering.py): `test_f5_clustering_4_clusters_on_29_tickers`, `test_kmeans_k_sweep_and_pca`.
  - [test_optimization.py](../tests/unit/test_optimization.py): `test_markowitz_long_only_and_full_investment`, `test_gmv_has_lowest_or_equal_variance_vs_equal_weight`, `test_cluster_caps_respected`.
  - [test_rolling_pipeline.py](../tests/integration/test_rolling_pipeline.py): `test_rolling_pipeline_500d_20d_on_vn30_returns`, `test_rolling_backtest_has_zero_lookahead_bias`.

---

## Phần 4: Ma trận Kiểm kê Toàn bộ Worktree & Trạng thái Liên kết

| Tầng KDD | Module `.py` (`src/vcm25/`) | Notebook / Script | Kiểm thử (`tests/`) | Đầu ra & Tài liệu Liên kết |
| :---: | :--- | :--- | :--- | :--- |
| **1. Thu thập** | [data_loader.py](../src/vcm25/data_loader.py) | [01_data_collection_and_eda.ipynb](../notebooks/01_data_collection_and_eda.ipynb) | — | [vn30_stock_data.csv](../data/raw/vn30_stock_data.csv), [VNIndex_VN30Index_data.csv](../data/raw/VNIndex_VN30Index_data.csv) |
| **2. EDA** | [data_loader.py](../src/vcm25/data_loader.py), [visualizer.py](../src/vcm25/visualizer.py) | [01_data_collection_and_eda.ipynb](../notebooks/01_data_collection_and_eda.ipynb) | — | [eda_report_v1.md](./reports/eda_report_v1.md), [vn30_cumulative_growth_2020_2025.png](../outputs/figures/vn30_cumulative_growth_2020_2025.png) |
| **3. Tiền xử lý** | [preprocessing.py](../src/vcm25/preprocessing.py), [contracts.py](../src/vcm25/contracts.py) | [02_preprocessing_and_features.ipynb](../notebooks/02_preprocessing_and_features.ipynb), [run_data_pipeline.py](../experiments/run_data_pipeline.py) | [test_features.py](../tests/unit/test_features.py) | [01_kdd_and_data_methodology.md](./01_kdd_and_data_methodology.md), [return_matrix_clean.csv](../data/processed/return_matrix_clean.csv), [vn30_correlation_heatmap.png](../outputs/figures/vn30_correlation_heatmap.png) |
| **4. Đặc trưng F1–F5** | [features.py](../src/vcm25/features.py), [contracts.py](../src/vcm25/contracts.py) | [02_preprocessing_and_features.ipynb](../notebooks/02_preprocessing_and_features.ipynb), [run_data_pipeline.py](../experiments/run_data_pipeline.py) | [test_features.py](../tests/unit/test_features.py) | [02_feature_and_clustering_spec.md](./02_feature_and_clustering_spec.md), [F5_Combined_Features.csv](../data/features/F5_Combined_Features.csv) |
| **5. Phân cụm** | [clustering.py](../src/vcm25/clustering.py), [visualizer.py](../src/vcm25/visualizer.py) | [03_behavioral_clustering_f5.ipynb](../notebooks/03_behavioral_clustering_f5.ipynb), [run_clustering_benchmark.py](../experiments/run_clustering_benchmark.py) | [test_clustering.py](../tests/unit/test_clustering.py) | [clustering_benchmark_f1_f5.csv](../outputs/tables/clustering_benchmark_f1_f5.csv), [f5_clusters_k4.csv](../outputs/tables/f5_clusters_k4.csv), [f5_3d_clusters_pca.png](../outputs/figures/f5_3d_clusters_pca.png) |
| **6. Markowitz** | [optimization.py](../src/vcm25/optimization.py), [contracts.py](../src/vcm25/contracts.py) | [04_markowitz_optimization.ipynb](../notebooks/04_markowitz_optimization.ipynb), [run_portfolio_backtest.py](../experiments/run_portfolio_backtest.py) | [test_optimization.py](../tests/unit/test_optimization.py) | [03_markowitz_and_backtest_spec.md](./03_markowitz_and_backtest_spec.md), [markowitz_static_weights.csv](../outputs/tables/markowitz_static_weights.csv) |
| **7. Rolling Backtest** | [backtesting.py](../src/vcm25/backtesting.py), [visualizer.py](../src/vcm25/visualizer.py) | [05_rolling_out_of_sample_backtest.ipynb](../notebooks/05_rolling_out_of_sample_backtest.ipynb), [run_portfolio_backtest.py](../experiments/run_portfolio_backtest.py) | [test_rolling_pipeline.py](../tests/integration/test_rolling_pipeline.py) | [rolling_backtest_metrics.csv](../outputs/tables/rolling_backtest_metrics.csv), [rolling_backtest_equity_curves.png](../outputs/figures/rolling_backtest_equity_curves.png) |

