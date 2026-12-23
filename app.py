"""
ĐỒ ÁN PHÂN TÍCH DỮ LIỆU TÀI CHÍNH NGÂN HÀNG - DA - SGU PIPELINE
HỆ THỐNG PHÂN TÍCH SỨC KHỎE TÀI CHÍNH & CẢNH BÁO SỚM NỢ XẤU 27 NHTM VIỆT NAM
(Streamlit Interactive Web Application - Phiên bản Nâng cấp)
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso

# ==============================================================================
# CẤU HÌNH TRANG & GIAO DIỆN CHUYÊN NGHIỆP
# ==============================================================================
st.set_page_config(
    page_title="VN Banking Risk & Clustering Dashboard | DA - SGU",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif;
    }

    .stApp {
        background-color: #F3F5F7;
        color: #102A3A;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #DCE2E8;
    }

    .masthead {
        background-color: #102A3A;
        border-bottom: 4px solid #0B5D69;
        padding: 22px 26px;
        border-radius: 10px;
        margin-bottom: 18px;
        color: #FFFFFF;
    }

    .masthead h1 {
        margin: 0;
        font-size: 23px;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #FFFFFF;
    }

    .masthead p {
        margin: 6px 0 0 0;
        font-size: 13.5px;
        color: #C7D6DF;
    }

    .bank-card {
        background-color: #F7F9FB;
        padding: 14px 15px;
        border-radius: 8px;
        border: 1px solid #DCE2E8;
        border-left: 4px solid #0B5D69;
        margin-bottom: 14px;
    }

    .bank-card .code-line {
        font-weight: 700;
        font-size: 15px;
        color: #102A3A;
        margin: 0 0 4px 0;
    }

    .bank-card .meta-line {
        margin: 3px 0;
        font-size: 12.8px;
        color: #364F5E;
        font-variant-numeric: tabular-nums;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE2E8;
        padding: 12px 14px;
        border-radius: 8px;
    }

    div[data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        color: #102A3A;
        font-weight: 700;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #DCE2E8;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE2E8;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        padding: 10px 16px;
        font-weight: 600;
        color: #364F5E;
    }

    .stTabs [aria-selected="true"] {
        background-color: #0B5D69 !important;
        color: #FFFFFF !important;
        border-color: #0B5D69 !important;
    }

    .status-banner {
        padding: 18px 20px;
        border-radius: 8px;
        border: 1px solid;
        margin-bottom: 12px;
        font-variant-numeric: tabular-nums;
    }
    .status-safe {
        background-color: #EDF7F2;
        border-color: #A7DAC0;
        border-left: 6px solid #1B7A4E;
        color: #124E32;
    }
    .status-watch {
        background-color: #FDF6E7;
        border-color: #E8C987;
        border-left: 6px solid #B87414;
        color: #6B4208;
    }
    .status-alert {
        background-color: #FBECEB;
        border-color: #E8ABA4;
        border-left: 6px solid #C43B2B;
        color: #7A1F14;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HẰNG SỐ & DỮ LIỆU
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "clean_data.csv")
DATA_CLUSTERED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_clustered_results.csv")
DATA_TRANSFORMED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_transformed_unscaled.csv")
DATA_TEST_PRED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_test_predictions.csv")

FEATURES_OLS = [
    "NPL", "ROA", "CAR", "LDR", "CIR", "SIZE", "Credit_Growth",
    "GDP", "CPI", "TUI", "Macro_Regime_COVID", "Macro_Regime_Post_COVID"
]

BANK_NAMES = {
    "ABB": "An Bình (ABBank)",
    "ACB": "Á Châu (ACB)",
    "BAB": "Bắc Á (Bac A Bank)",
    "BID": "Đầu tư & Phát triển VN (BIDV)",
    "BVB": "Bản Việt (BVBank)",
    "CTG": "Công Thương VN (VietinBank)",
    "EIB": "Xuất Nhập Khẩu VN (Eximbank)",
    "HDB": "Phát triển TP.HCM (HDBank)",
    "KLB": "Kiên Long (KienlongBank)",
    "LPB": "Lộc Phát VN (LPBank)",
    "MBB": "Quân Đội (MB Bank)",
    "MSB": "Hàng Hải VN (MSB)",
    "NAB": "Nam Á (Nam A Bank)",
    "NVB": "Quốc Dân (NCB)",
    "OCB": "Phương Đông (OCB)",
    "PGB": "Thịnh Vượng & Phát triển (PGBank)",
    "SGB": "Sài Gòn Công Thương (Saigonbank)",
    "SHB": "Sài Gòn - Hà Nội (SHB)",
    "SSB": "Đông Nam Á (SeABank)",
    "STB": "Sài Gòn Thương Tín (Sacombank)",
    "TCB": "Kỹ Thương VN (Techcombank)",
    "TPB": "Tiên Phong (TPBank)",
    "VAB": "Việt Á (VietABank)",
    "VBB": "Việt Nam Thương Tín (VietBank)",
    "VCB": "Ngoại Thương VN (Vietcombank)",
    "VIB": "Quốc Tế VN (VIB)",
    "VPB": "Việt Nam Thịnh Vượng (VPBank)",
}

CLUSTER_COLORS = {
    "Cụm 0: Trụ cột Quy mô lớn (Big 4 & SHB)": "#0B5D69",
    "Cụm 2: Tư nhân Bán lẻ Năng động & Sinh lời cao": "#1B7A4E",
    "Cụm 1: NHTM Quy mô Nhỏ & Trung bình": "#B87414",
    "Cụm 3: Ngân hàng Tái cơ cấu (Ngoại lệ NVB)": "#C43B2B",
}


@st.cache_data
def load_all_data():
    df_clean = pd.read_csv(DATA_CLEAN_PATH)
    df_clust = pd.read_csv(DATA_CLUSTERED_PATH)
    df_trans = pd.read_csv(DATA_TRANSFORMED_PATH)
    df_test_pred = pd.read_csv(DATA_TEST_PRED_PATH)
    return df_clean, df_clust, df_trans, df_test_pred


@st.cache_resource
def load_models_and_metrics(df_trans):
    train = df_trans[df_trans["Split_Set"] == "Train"].copy()
    test = df_trans[df_trans["Split_Set"] == "Test"].copy()
    train_no_nvb = train[train["Bank"] != "NVB"].copy()

    # OLS No-NVB (26 NH lành mạnh) + HC3
    X_train_no_nvb = sm.add_constant(train_no_nvb[FEATURES_OLS], has_constant="add")
    y_train_no_nvb = train_no_nvb["Target_NPL_next"]
    ols_no_nvb = sm.OLS(y_train_no_nvb, X_train_no_nvb).fit()
    ols_no_nvb_hc3 = sm.OLS(y_train_no_nvb, X_train_no_nvb).fit(cov_type="HC3")

    # Bảng hệ số HC3 + Standardized Beta
    s_y = y_train_no_nvb.std()
    hc3_rows = []
    for feat in FEATURES_OLS:
        s_x = train_no_nvb[feat].std()
        coef = float(ols_no_nvb_hc3.params[feat])
        hc3_rows.append({
            "Biến số": feat,
            "Hệ số B": coef,
            "SE (HC3)": float(ols_no_nvb_hc3.bse[feat]),
            "t-stat (HC3)": float(ols_no_nvb_hc3.tvalues[feat]),
            "p-value (HC3)": float(ols_no_nvb_hc3.pvalues[feat]),
            "Std Beta": coef * (s_x / s_y),
            "Ý nghĩa (5%)": "Có ý nghĩa" if ols_no_nvb_hc3.pvalues[feat] < 0.05 else "Không có ý nghĩa",
        })
    df_hc3 = pd.DataFrame(hc3_rows).sort_values("Std Beta", key=lambda s: s.abs(), ascending=False)

    # Đối chiếu 9 mô hình trên Tập Test (81 obs & 78 obs No-NVB)
    X_train_all = sm.add_constant(train[FEATURES_OLS], has_constant="add")
    X_test_all = sm.add_constant(test[FEATURES_OLS], has_constant="add")
    ols_all = sm.OLS(train["Target_NPL_next"], X_train_all).fit()

    scaler_x = (train[FEATURES_OLS] - train[FEATURES_OLS].mean()) / train[FEATURES_OLS].std()
    scaler_x_test = (test[FEATURES_OLS] - train[FEATURES_OLS].mean()) / train[FEATURES_OLS].std()
    ridge = Ridge(alpha=1.0).fit(scaler_x, train["Target_NPL_next"])
    lasso = Lasso(alpha=0.0001, random_state=42).fit(scaler_x, train["Target_NPL_next"])
    rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42).fit(
        train[FEATURES_OLS], train["Target_NPL_next"]
    )
    panel_ar_all = sm.OLS(
        train["Target_NPL_next"], sm.add_constant(train["NPL"], has_constant="add")
    ).fit()
    panel_ar_no_nvb = sm.OLS(
        train_no_nvb["Target_NPL_next"], sm.add_constant(train_no_nvb["NPL"], has_constant="add")
    ).fit()

    models_dict = {
        "OLS Đa biến (26 NH - loại NVB)": ols_no_nvb.predict(X_test_all).values,
        "Panel AR(1) (26 NH - loại NVB)": panel_ar_no_nvb.predict(sm.add_constant(test["NPL"], has_constant="add")).values,
        "Random Forest Regressor": rf.predict(test[FEATURES_OLS]),
        "Naive Baseline (y_t+1 = y_t)": test["NPL"].values,
        "OLS Đa biến (27 NH - có NVB)": ols_all.predict(X_test_all).values,
        "Ridge Regression (L2)": ridge.predict(scaler_x_test),
        "Lasso Regression (L1)": lasso.predict(scaler_x_test),
        "Panel AR(1) Toàn bộ (27 NH)": panel_ar_all.predict(sm.add_constant(test["NPL"], has_constant="add")).values,
        "Mean Baseline": np.full(len(test), float(train["Target_NPL_next"].mean())),
    }

    y_test = test["Target_NPL_next"].values
    mask_no_nvb = (test["Bank"] != "NVB").values

    def eval_subset(mask=None):
        y_e = y_test[mask] if mask is not None else y_test
        tss = np.sum((y_e - np.mean(y_e)) ** 2)
        rows = []
        for name, pred in models_dict.items():
            p_e = pred[mask] if mask is not None else pred
            ess = np.sum((y_e - p_e) ** 2)
            rows.append({
                "Mô hình": name,
                "R² Test": 1.0 - ess / tss,
                "MAE (%)": mean_absolute_error(y_e, p_e) * 100,
                "RMSE (%)": root_mean_squared_error(y_e, p_e) * 100,
                "MAPE (%)": np.mean(np.abs((y_e - p_e) / y_e)) * 100,
            })
        return pd.DataFrame(rows).sort_values("R² Test", ascending=False).reset_index(drop=True)

    return ols_no_nvb, df_hc3, eval_subset(None), eval_subset(mask_no_nvb)


def predict_horizon(ols_model, base_row, steps=4):
    """Dự báo đệ quy t+1..t+steps và tính KTC 95% cho t+1."""
    df_row = pd.DataFrame([base_row])
    pred_1q = ols_model.get_prediction(df_row).summary_frame(alpha=0.05)
    q1 = max(0.0, float(pred_1q["mean"].values[0] * 100))
    ci_low = max(0.0, float(pred_1q["mean_ci_lower"].values[0] * 100))
    ci_up = max(0.0, float(pred_1q["mean_ci_upper"].values[0] * 100))

    path = [base_row["NPL"] * 100.0, q1]
    cur = q1 / 100.0
    for _ in range(steps - 1):
        nxt = base_row.copy()
        nxt["NPL"] = cur
        cur = max(0.0, float(ols_model.predict(pd.DataFrame([nxt])).values[0]))
        path.append(cur * 100.0)
    return q1, ci_low, ci_up, path


# Tải dữ liệu & mô hình
df_clean, df_clust, df_trans, df_test_pred = load_all_data()
ols_model, df_hc3, metrics_81, metrics_78 = load_models_and_metrics(df_trans)

# ==============================================================================
# MASTHEAD & SIDEBAR
# ==============================================================================
st.markdown("""
<div class="masthead">
    <h1>Hệ thống Đánh giá Sức khỏe Tài chính & Cảnh báo sớm Nợ xấu NHTM Việt Nam</h1>
    <p>Đồ án Phân tích Dữ liệu (DA - SGU) | 27 Ngân hàng Thương mại | 28 Quý liên tục (2018Q1 – 2024Q4, 756 quan sát sạch)</p>
</div>
""", unsafe_allow_html=True)

# Biểu trưng SVG nội bộ (hoạt động 100% offline, không phụ thuộc link ảnh ngoài)
st.sidebar.markdown("""
<div style="display:flex; align-items:center; gap:10px; padding:6px 0 12px 0; border-bottom:1px solid #DCE2E8; margin-bottom:12px;">
    <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect width="36" height="36" rx="8" fill="#102A3A"/>
        <path d="M18 7L29 13V15H7V13L18 7Z" fill="#0B5D69"/>
        <rect x="10" y="17" width="3" height="9" fill="#FFFFFF"/>
        <rect x="16.5" y="17" width="3" height="9" fill="#FFFFFF"/>
        <rect x="23" y="17" width="3" height="9" fill="#FFFFFF"/>
        <rect x="7" y="27" width="22" height="2.5" rx="1" fill="#63B4BE"/>
    </svg>
    <div>
        <div style="font-weight:700; font-size:14px; color:#102A3A; line-height:1.2;">VN Banking Risk Desk</div>
        <div style="font-size:11.5px; color:#4A6070;">DA - SGU Quantitative Pipeline</div>
    </div>
</div>
""", unsafe_allow_html=True)

all_banks = sorted(df_clean["Bank"].unique())
selected_bank = st.sidebar.selectbox(
    "Chọn Ngân hàng Thương mại:",
    all_banks,
    index=all_banks.index("VCB"),
    format_func=lambda b: f"{b} — {BANK_NAMES.get(b, b)}",
)

bank_info = df_clust[df_clust["Bank"] == selected_bank].iloc[0]
dbscan_label = "Ngoại lệ / Đặc biệt (DBSCAN = -1)" if bank_info["Cluster_DBSCAN"] == -1 else "Cụm cốt lõi (DBSCAN = 0)"

st.sidebar.markdown(f"""
<div class="bank-card">
    <p class="code-line">{selected_bank} — {BANK_NAMES.get(selected_bank, selected_bank)}</p>
    <p class="meta-line"><b>Phân cụm K=4:</b> {bank_info['Cluster_Name_K4']}</p>
    <p class="meta-line"><b>Tổng tài sản TB:</b> {bank_info['Size_Abs']:,.0f} Tỷ VNĐ</p>
    <p class="meta-line"><b>Quán tính Nợ xấu (ρ):</b> {bank_info['rho_NPL']:.4f}</p>
    <p class="meta-line"><b>DBSCAN:</b> {dbscan_label}</p>
</div>
""", unsafe_allow_html=True)

time_options = [
    "Toàn bộ giai đoạn (2018 - 2024)",
    "Trước COVID (2018Q1 - 2019Q4)",
    "Trong COVID (2020Q1 - 2021Q4)",
    "Hậu COVID (2022Q1 - 2024Q4)",
]
selected_regime = st.sidebar.radio("Giai đoạn phân tích:", time_options)

with st.sidebar.expander("10 Con số Vàng bảo vệ đồ án"):
    st.markdown("""
    - **756** quan sát sạch (27 NH × 28 quý).
    - **19** ô `NPL=0` xử lý bằng `ffill` + trung vị nhóm.
    - **77.8% / 11.1% / 11.1%** chia tập theo thời gian.
    - **k = 4** (`Silhouette = 0.2793`), tách 4 nhóm nghiệp vụ.
    - **ρ = 0.41** (Cụm Big 4 & SHB) vs **ρ = 0.84** (Bán lẻ tư nhân).
    - **69.49%** phương sai giải thích trên mặt phẳng PCA 2D.
    - **3 tín hiệu HC3** (`p < 0.02`): `TUI`, `CPI`, `Credit_Growth`.
    - **R² = 0.9411** (`OLS No-NVB`, 81 obs Test).
    - **52.3% vs 19.3%** tỷ lệ ở vùng An toàn (NH Lớn vs Nhỏ).
    - **3.48%** NPL tích lũy 4 quý kịch bản Căng thẳng (vượt trần 3%).
    """)

# Lọc chuỗi thời gian cho ngân hàng đang chọn
df_b_full = df_clean[df_clean["Bank"] == selected_bank].sort_values("Time").copy()
df_b = df_b_full.copy()
if selected_regime == "Trước COVID (2018Q1 - 2019Q4)":
    df_b = df_b[df_b["Macro_Regime"] == "Pre_COVID"]
elif selected_regime == "Trong COVID (2020Q1 - 2021Q4)":
    df_b = df_b[df_b["Macro_Regime"] == "COVID"]
elif selected_regime == "Hậu COVID (2022Q1 - 2024Q4)":
    df_b = df_b[df_b["Macro_Regime"] == "Post_COVID"]

latest_q = df_b.iloc[-1]
latest_overall = df_b_full.iloc[-1]

# ==============================================================================
# ĐỒNG BỘ SESSION STATE CHO TAB 3 (KHẮC PHỤC TRIỆT ĐỂ LỖI PRESET SLIDER)
# ==============================================================================
def _set_sliders_for_scenario(bank_row, scenario="baseline"):
    npl = float(np.clip(bank_row["NPL"] * 100.0, 0.1, 15.0))
    roa = float(bank_row["ROA"] * 100.0)
    car = float(bank_row["CAR"] * 100.0)
    ldr = float(bank_row["LDR"] * 100.0)
    cir = float(bank_row["CIR"] * 100.0)
    cg, gdp, cpi, tui = 3.5, 6.5, 103.5, 35.0

    if scenario == "stress":
        # Thuần vĩ mô & nội tại — tuyệt đối KHÔNG nhân tay NPL
        roa -= 0.5
        car -= 1.5
        ldr += 10.0
        cir += 6.0
        cg, gdp, cpi, tui = 5.5, 3.5, 105.5, 85.0
    elif scenario == "favorable":
        roa += 0.3
        car += 1.5
        ldr -= 5.0
        cir -= 3.0
        cg, gdp, cpi, tui = 3.0, 7.5, 102.0, 15.0

    st.session_state["st_npl"] = round(float(np.clip(npl, 0.1, 15.0)), 2)
    st.session_state["st_roa"] = round(float(np.clip(roa, -1.0, 5.0)), 2)
    st.session_state["st_car"] = round(float(np.clip(car, 3.0, 20.0)), 1)
    st.session_state["st_ldr"] = round(float(np.clip(ldr, 50.0, 120.0)), 1)
    st.session_state["st_cir"] = round(float(np.clip(cir, 15.0, 95.0)), 1)
    st.session_state["st_cg"] = cg
    st.session_state["st_gdp"] = gdp
    st.session_state["st_cpi"] = cpi
    st.session_state["st_tui"] = tui
    st.session_state["st_active_preset"] = scenario


if st.session_state.get("st_loaded_bank") != selected_bank:
    st.session_state["st_loaded_bank"] = selected_bank
    _set_sliders_for_scenario(latest_overall, "baseline")

# ==============================================================================
# 4 TABS CHÍNH (GIỮ CHUẨN KEYWORD QA CHO TAB 1, 2, 3 + MỞ RỘNG TAB 4)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    " TAB 1: BẢNG ĐIỂM KPI & XU HƯỚNG TÀI CHÍNH",
    " TAB 2: KHÔNG GIAN GOM CỤM & PCA 2D",
    " TAB 3: DỰ BÁO SỚM & STRESS TESTING NỢ XẤU",
    " TAB 4: ĐÁNH GIÁ MÔ HÌNH & TẬP TEST",
])

# ==============================================================================
# TAB 1: KPI SCORECARD, COMBO CHART & RADAR CHUẨN HÓA
# ==============================================================================
with tab1:
    st.subheader(f"Hồ sơ Tài chính & Xu hướng Tín dụng: {selected_bank} — {BANK_NAMES.get(selected_bank, selected_bank)}")
    st.caption(f"Kỳ ghi nhận mới nhất trong bộ lọc: {latest_q['Time']} | Giai đoạn: {selected_regime}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    prev_q = df_b.iloc[-2] if len(df_b) > 1 else None

    c1.metric(
        "Tỷ lệ Nợ xấu NPL",
        f"{latest_q['NPL']*100:.2f}%",
        delta=f"{(latest_q['NPL'] - prev_q['NPL'])*100:+.2f}% QoQ" if prev_q is not None else None,
        delta_color="inverse",
    )
    c2.metric(
        "Sinh lời ROA",
        f"{latest_q['ROA']*100:.2f}%",
        delta=f"{(latest_q['ROA'] - prev_q['ROA'])*100:+.2f}%" if prev_q is not None else None,
    )
    c3.metric(
        "Sinh lời ROE",
        f"{latest_q['ROE']*100:.2f}%",
        delta=f"{(latest_q['ROE'] - prev_q['ROE'])*100:+.2f}%" if prev_q is not None else None,
    )
    c4.metric("VCSH/TTS (CAR)", f"{latest_q['CAR']*100:.2f}%")
    c5.metric("Cho vay/Huy động LDR", f"{latest_q['LDR']*100:.2f}%")
    c6.metric("Chi phí/Thu nhập CIR", f"{latest_q['CIR']*100:.2f}%", delta_color="inverse")

    st.markdown("---")
    col_chart, col_bench = st.columns([1.55, 1.0])

    with col_chart:
        ind_npl = (
            df_clean[(df_clean["Bank"] != "NVB") & (df_clean["Time"].isin(df_b["Time"]))]
            .groupby("Time")["NPL"]
            .mean()
            .reindex(df_b["Time"])
            * 100.0
        )

        fig_combo = go.Figure()
        fig_combo.add_trace(go.Bar(
            x=df_b["Time"], y=df_b["ROA"] * 100, name="ROA (%)",
            marker_color="#1B7A4E", opacity=0.8, yaxis="y1",
        ))
        fig_combo.add_trace(go.Bar(
            x=df_b["Time"], y=df_b["ROE"] * 100, name="ROE (%)",
            marker_color="#0B5D69", opacity=0.55, yaxis="y1",
        ))
        fig_combo.add_trace(go.Scatter(
            x=df_b["Time"], y=df_b["NPL"] * 100, name=f"NPL {selected_bank} (%)",
            mode="lines+markers", line=dict(color="#C43B2B", width=3),
            marker=dict(size=7), yaxis="y2",
        ))
        fig_combo.add_trace(go.Scatter(
            x=df_b["Time"], y=ind_npl.values, name="TB Ngành 26 NH (%)",
            mode="lines", line=dict(color="#4A6070", width=2, dash="dot"),
            yaxis="y2",
        ))
        fig_combo.add_hline(
            y=3.0, line_dash="dash", line_color="#C43B2B", yref="y2",
            annotation_text="Trần an toàn NHNN 3.0%", annotation_position="top right",
        )
        fig_combo.update_layout(
            title=f"Biểu đồ Combo: Sinh lời (ROA/ROE) và Nợ xấu (NPL) — {selected_bank}",
            xaxis_title="Quý (Time)",
            yaxis=dict(title="Tỷ suất Sinh lời (%)", side="left", showgrid=False),
            yaxis2=dict(title="Tỷ lệ Nợ xấu NPL (%)", side="right", overlaying="y", showgrid=True, gridcolor="#E8EDF1"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=440,
            margin=dict(l=40, r=45, t=70, b=40),
        )
        st.plotly_chart(fig_combo, width="stretch")

    with col_bench:
        # Chuẩn hóa Min-Max 0-100 trên 26 NH lành mạnh để các trục Radar cân xứng (không bị LDR đè ROA)
        ref_26 = df_clust[df_clust["Bank"] != "NVB"]
        b_avg = df_clust[df_clust["Bank"] == selected_bank].iloc[0]
        med_26 = ref_26[["ROA", "ROE", "CAR", "LDR", "CIR", "NPL"]].median()

        def norm_score(val, col, invert=False):
            lo, hi = float(ref_26[col].min()), float(ref_26[col].max())
            if hi <= lo:
                return 50.0
            pct = (float(val) - lo) / (hi - lo) * 100.0
            if invert:
                pct = 100.0 - pct
            return float(np.clip(pct, 0.0, 100.0))

        radar_axes = [
            ("ROA", "ROA", False),
            ("ROE", "ROE", False),
            ("CAR (Vốn)", "CAR", False),
            ("LDR (Thanh khoản)", "LDR", True),
            ("CIR (Hiệu quả CP)", "CIR", True),
            ("NPL (An toàn nợ)", "NPL", True),
        ]
        theta = [a[0] for a in radar_axes]
        r_bank = [norm_score(b_avg[a[1]], a[1], a[2]) for a in radar_axes]
        r_med = [norm_score(med_26[a[1]], a[1], a[2]) for a in radar_axes]
        txt_bank = [f"{b_avg[a[1]]*100:.2f}%" for a in radar_axes]
        txt_med = [f"{med_26[a[1]]*100:.2f}%" for a in radar_axes]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=r_bank + [r_bank[0]], theta=theta + [theta[0]],
            text=txt_bank + [txt_bank[0]],
            hovertemplate="%{theta}<br>Điểm chuẩn hóa: %{r:.1f}/100<br>Thực tế: %{text}<extra>" + selected_bank + "</extra>",
            fill="toself", name=selected_bank,
            line=dict(color="#0B5D69", width=2.5), fillcolor="rgba(11, 93, 105, 0.22)",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=r_med + [r_med[0]], theta=theta + [theta[0]],
            text=txt_med + [txt_med[0]],
            hovertemplate="%{theta}<br>Điểm chuẩn hóa: %{r:.1f}/100<br>Thực tế: %{text}<extra>Trung vị 26 NH</extra>",
            fill="toself", name="Trung vị 26 NH",
            line=dict(color="#B87414", width=2, dash="dash"), fillcolor="rgba(184, 116, 20, 0.12)",
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10))),
            title="So sánh Năng lực Tài chính (Thang điểm chuẩn hóa 0–100)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            paper_bgcolor="#FFFFFF",
            height=440,
            margin=dict(l=45, r=45, t=60, b=50),
        )
        st.plotly_chart(fig_radar, width="stretch")

    # Bảng so sánh các ngân hàng cùng cụm
    st.markdown(f"#### So sánh nhanh các ngân hàng cùng cụm với `{selected_bank}` ({bank_info['Cluster_Name_K4']})")
    peers = df_clust[df_clust["Cluster_K4"] == bank_info["Cluster_K4"]].sort_values("NPL").copy()
    peers_disp = pd.DataFrame({
        "Mã NH": peers["Bank"],
        "Tên Ngân hàng": peers["Bank"].map(lambda x: BANK_NAMES.get(x, x)),
        "Tổng TS TB (Tỷ)": peers["Size_Abs"],
        "ROA (%)": peers["ROA"] * 100,
        "ROE (%)": peers["ROE"] * 100,
        "CAR (%)": peers["CAR"] * 100,
        "CIR (%)": peers["CIR"] * 100,
        "NPL TB (%)": peers["NPL"] * 100,
        "Quán tính ρ": peers["rho_NPL"],
    })
    st.dataframe(
        peers_disp.style.format({
            "Tổng TS TB (Tỷ)": "{:,.0f}",
            "ROA (%)": "{:.2f}%",
            "ROE (%)": "{:.2f}%",
            "CAR (%)": "{:.2f}%",
            "CIR (%)": "{:.2f}%",
            "NPL TB (%)": "{:.2f}%",
            "Quán tính ρ": "{:.3f}",
        }),
        width="stretch",
        hide_index=True,
    )

# ==============================================================================
# TAB 2: CLUSTERING EXPLORER & PCA 2D
# ==============================================================================
with tab2:
    st.subheader("Không gian Phân cụm Sức khỏe Ngân hàng (PCA 2D)")
    st.markdown(
        "Phân cụm 27 NHTM dựa trên 8 đặc trưng chuẩn hóa (`SIZE`, `ROA`, `ROE`, `CAR`, `LDR`, `CIR`, `NPL` và quán tính `rho_NPL`). "
        "Mặt phẳng **PCA 2D** giải thích **69.49%** phương sai dữ liệu (**PC1: 50.98%** — Quy mô & Hiệu quả; **PC2: 18.51%** — Đệm vốn & Quán tính nợ)."
    )

    col_pca, col_table = st.columns([1.4, 1.0])

    with col_pca:
        fig_pca = px.scatter(
            df_clust,
            x="PC1",
            y="PC2",
            color="Cluster_Name_K4",
            hover_name="Bank",
            hover_data={
                "Size_Abs": ":,.0f",
                "ROA": ":.2%",
                "NPL": ":.2%",
                "rho_NPL": ":.3f",
                "PC1": ":.2f",
                "PC2": ":.2f",
            },
            text="Bank",
            size="Size_Abs",
            size_max=34,
            title="Bản đồ Vị thế 27 NHTM trên Mặt phẳng PCA 2D (K-Means k = 4)",
            color_discrete_map=CLUSTER_COLORS,
            height=520,
        )
        b_sel = df_clust[df_clust["Bank"] == selected_bank].iloc[0]
        fig_pca.add_trace(go.Scatter(
            x=[b_sel["PC1"]],
            y=[b_sel["PC2"]],
            mode="markers+text",
            marker=dict(size=22, color="#FFD166", symbol="star", line=dict(color="#102A3A", width=2)),
            text=[f"★ {selected_bank}"],
            textposition="top center",
            name=f"Đang chọn: {selected_bank}",
        ))
        fig_pca.update_traces(textposition="bottom center", textfont=dict(size=10))
        fig_pca.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis=dict(title="PC1 — Quy mô & Hiệu quả sinh lời (50.98%)", gridcolor="#E8EDF1", zerolinecolor="#CBD5E1"),
            yaxis=dict(title="PC2 — Đệm vốn VCSH/TTS & Quán tính nợ (18.51%)", gridcolor="#E8EDF1", zerolinecolor="#CBD5E1"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, title=""),
            margin=dict(l=40, r=20, t=55, b=80),
        )
        st.plotly_chart(fig_pca, width="stretch")

    with col_table:
        st.markdown("#### Hồ sơ 4 Cụm Ngân hàng (Cấu hình k = 4)")
        cluster_summary = (
            df_clust.groupby(["Cluster_K4", "Cluster_Name_K4"])
            .agg(
                Số_NH=("Bank", "count"),
                Tổng_TS_TB=("Size_Abs", "mean"),
                ROA_TB=("ROA", lambda x: x.mean() * 100),
                NPL_TB=("NPL", lambda x: x.mean() * 100),
                CAR_TB=("CAR", lambda x: x.mean() * 100),
                rho_TB=("rho_NPL", "mean"),
            )
            .reset_index()
            .sort_values("Cluster_K4")
        )
        st.dataframe(
            cluster_summary.drop(columns=["Cluster_K4"]).style.format({
                "Tổng_TS_TB": "{:,.0f} Tỷ",
                "ROA_TB": "{:.2f}%",
                "NPL_TB": "{:.2f}%",
                "CAR_TB": "{:.2f}%",
                "rho_TB": "{:.2f}",
            }),
            width="stretch",
            hide_index=True,
        )

        # Biểu đồ cột Quán tính nợ xấu ρ theo từng cụm
        fig_rho = go.Figure(go.Bar(
            x=cluster_summary["rho_TB"],
            y=[n.split(":")[0] for n in cluster_summary["Cluster_Name_K4"]],
            orientation="h",
            marker_color=[CLUSTER_COLORS[n] for n in cluster_summary["Cluster_Name_K4"]],
            text=[f"ρ = {v:.2f}" for v in cluster_summary["rho_TB"]],
            textposition="outside",
        ))
        fig_rho.add_vline(x=1.0, line_dash="dash", line_color="#C43B2B", annotation_text="Ngưỡng không dừng (ρ = 1.0)")
        fig_rho.update_layout(
            title="Phân hóa Quán tính Nợ xấu (ρ) giữa 4 Cụm",
            xaxis=dict(title="Hệ số tự hồi quy ρ_NPL", range=[0, 1.32], gridcolor="#E8EDF1"),
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=240,
            margin=dict(l=20, r=30, t=45, b=35),
        )
        st.plotly_chart(fig_rho, width="stretch")

        same_cluster_banks = sorted(df_clust[df_clust["Cluster_K4"] == bank_info["Cluster_K4"]]["Bank"].tolist())
        st.info(f"Ngân hàng cùng cụm với **{selected_bank}**: `{', '.join(same_cluster_banks)}`")

# ==============================================================================
# TAB 3: INTERACTIVE NPL PREDICTOR & STRESS TESTING (SESSION_STATE SYNCED)
# ==============================================================================
with tab3:
    st.subheader("Mô phỏng & Dự báo Sớm Rủi ro Nợ xấu (Mô hình OLS No-NVB — 26 NH Lành mạnh)")
    st.markdown(
        "Mô hình huấn luyện trên **26 NHTM lành mạnh** (loại trừ ngoại lệ tái cơ cấu `NVB`, "
        "`R² Test = 0.9411` trên 81 obs, `ρ = 0.8601 < 1`), bảo toàn ý nghĩa thống kê HC3 (`p < 0.02`) của `TUI`, `CPI` và `Credit_Growth` QoQ. "
        "Các nút kịch bản dưới đây mô phỏng **cú sốc thuần vĩ mô & nội tại (KHÔNG nhân tay NPL hiện tại)**."
    )

    sc_col1, sc_col2, sc_col3 = st.columns(3)
    sc_col1.button(
        "Kịch bản Cơ sở (Baseline)",
        on_click=_set_sliders_for_scenario,
        args=(latest_overall, "baseline"),
        width="stretch",
        type="primary" if st.session_state.get("st_active_preset") == "baseline" else "secondary",
    )
    sc_col2.button(
        "Kịch bản Căng thẳng (Adverse Stress)",
        on_click=_set_sliders_for_scenario,
        args=(latest_overall, "stress"),
        width="stretch",
        type="primary" if st.session_state.get("st_active_preset") == "stress" else "secondary",
    )
    sc_col3.button(
        "Kịch bản Phục hồi (Favorable)",
        on_click=_set_sliders_for_scenario,
        args=(latest_overall, "favorable"),
        width="stretch",
        type="primary" if st.session_state.get("st_active_preset") == "favorable" else "secondary",
    )

    st.markdown("#### Bảng Tham số Đầu vào (Nội tại Ngân hàng & Vĩ mô)")
    p_col1, p_col2, p_col3 = st.columns(3)

    with p_col1:
        in_npl = st.slider("Tỷ lệ Nợ xấu Hiện tại NPL (%)", 0.1, 15.0, key="st_npl", step=0.05)
        in_roa = st.slider("Tỷ suất Sinh lời ROA (%)", -1.0, 5.0, key="st_roa", step=0.05)
        in_car = st.slider("VCSH/Tổng tài sản - CAR Proxy (%)", 3.0, 20.0, key="st_car", step=0.1)

    with p_col2:
        in_ldr = st.slider("Tỷ lệ Dư nợ/Huy động LDR (%)", 50.0, 120.0, key="st_ldr", step=0.5)
        in_cir = st.slider("Tỷ lệ Chi phí Hoạt động CIR (%)", 15.0, 95.0, key="st_cir", step=0.5)
        in_credit = st.slider(
            "Tăng trưởng Tín dụng Quý - QoQ (%)", -5.0, 15.0, key="st_cg", step=0.5,
            help="Đơn vị theo quý (QoQ) khớp với dữ liệu huấn luyện (3.5%/quý ≈ 14%/năm).",
        )

    with p_col3:
        in_gdp = st.slider("Tăng trưởng Kinh tế GDP (%)", 1.0, 10.0, key="st_gdp", step=0.1)
        in_cpi = st.slider("Chỉ số Giá Tiêu dùng CPI (%)", 98.0, 110.0, key="st_cpi", step=0.1)
        in_tui = st.slider("Bất định Tin tức TUI (Bài/Quý)", 5.0, 120.0, key="st_tui", step=1.0)

    def _build_row(npl_pct, roa_pct, car_pct, ldr_pct, cir_pct, cg_pct, gdp_pct, cpi_val, tui_val, size_val):
        return {
            "const": 1.0,
            "NPL": npl_pct / 100.0,
            "ROA": roa_pct / 100.0,
            "CAR": car_pct / 100.0,
            "LDR": ldr_pct / 100.0,
            "CIR": cir_pct / 100.0,
            "SIZE": float(size_val),
            "Credit_Growth": cg_pct / 100.0,
            "GDP": gdp_pct / 100.0,
            "CPI": cpi_val,
            "TUI": tui_val,
            "Macro_Regime_COVID": 0,
            "Macro_Regime_Post_COVID": 1,
        }

    row_user = _build_row(in_npl, in_roa, in_car, in_ldr, in_cir, in_credit, in_gdp, in_cpi, in_tui, bank_info["SIZE"])
    pred_val, ci_low, ci_up, path_user = predict_horizon(ols_model, row_user, steps=4)
    pred_val_4q = path_user[-1]

    # Đường tham chiếu Baseline và Adverse Stress cho đúng ngân hàng hiện tại
    row_base_ref = _build_row(
        float(latest_overall["NPL"] * 100), float(latest_overall["ROA"] * 100),
        float(latest_overall["CAR"] * 100), float(latest_overall["LDR"] * 100),
        float(latest_overall["CIR"] * 100), 3.5, 6.5, 103.5, 35.0, bank_info["SIZE"],
    )
    row_stress_ref = _build_row(
        float(latest_overall["NPL"] * 100), max(0.0, float(latest_overall["ROA"] * 100) - 0.5),
        max(4.0, float(latest_overall["CAR"] * 100) - 1.5), min(120.0, float(latest_overall["LDR"] * 100) + 10.0),
        min(90.0, float(latest_overall["CIR"] * 100) + 6.0), 5.5, 3.5, 105.5, 85.0, bank_info["SIZE"],
    )
    _, _, _, path_base_ref = predict_horizon(ols_model, row_base_ref, steps=4)
    _, _, _, path_stress_ref = predict_horizon(ols_model, row_stress_ref, steps=4)

    st.markdown("---")
    if pred_val < 1.5:
        cls_name, title_txt, note_txt = (
            "status-safe",
            f"Vùng An toàn cao (Quý t+1): {pred_val:.2f}%",
            "Chất lượng tín dụng ổn định, dưới xa ngưỡng kiểm soát 3.0% của NHNN.",
        )
    elif pred_val <= 3.0:
        cls_name, title_txt, note_txt = (
            "status-watch",
            f"Vùng Cần chú ý (Quý t+1): {pred_val:.2f}%",
            "Nên giám sát sát danh mục tín dụng nhạy cảm và duy trì bộ đệm trích lập dự phòng.",
        )
    else:
        cls_name, title_txt, note_txt = (
            "status-alert",
            f"Vùng Báo động đỏ (Quý t+1): {pred_val:.2f}%",
            "Vượt trần an toàn 3.0% của NHNN — cần kích hoạt phương án kiểm soát rủi ro và trích lập bổ sung.",
        )

    st.markdown(f"""
    <div class="status-banner {cls_name}">
        <h3 style="margin:0; font-size:21px;">{title_txt}</h3>
        <p style="margin:6px 0 0 0; font-size:14px;">
            Khoảng tin cậy 95%: <b>[{ci_low:.2f}% – {ci_up:.2f}%]</b> &nbsp;|&nbsp;
            Dự báo Tích lũy 4 quý (t+4): <b>{pred_val_4q:.2f}%</b> &nbsp;|&nbsp;
            {note_txt}
        </p>
    </div>
    """, unsafe_allow_html=True)

    res_col1, res_col2 = st.columns([1.0, 1.45])

    with res_col1:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pred_val,
            delta={"reference": in_npl, "increasing": {"color": "#C43B2B"}, "decreasing": {"color": "#1B7A4E"}, "suffix": "%"},
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": f"Thước đo Rủi ro NPL t+1 ({selected_bank})"},
            gauge={
                "axis": {"range": [0, max(8.0, pred_val + 1.5)]},
                "bar": {"color": "#0B5D69"},
                "steps": [
                    {"range": [0, 1.5], "color": "#EDF7F2"},
                    {"range": [1.5, 3.0], "color": "#FDF6E7"},
                    {"range": [3.0, max(8.0, pred_val + 1.5)], "color": "#FBECEB"},
                ],
                "threshold": {"line": {"color": "#C43B2B", "width": 4}, "thickness": 0.78, "value": 3.0},
            },
        ))
        fig_gauge.update_layout(height=320, paper_bgcolor="#FFFFFF", margin=dict(l=25, r=25, t=50, b=15))
        st.plotly_chart(fig_gauge, width="stretch")

    with res_col2:
        horizons = ["Hiện tại (t)", "Quý t+1", "Quý t+2", "Quý t+3", "Quý t+4 (1 năm)"]
        fig_traj = go.Figure()
        fig_traj.add_trace(go.Scatter(
            x=horizons, y=path_stress_ref, name="Tham chiếu Căng thẳng",
            mode="lines", line=dict(color="#C43B2B", width=1.8, dash="dot"),
        ))
        fig_traj.add_trace(go.Scatter(
            x=horizons, y=path_base_ref, name="Tham chiếu Cơ sở",
            mode="lines", line=dict(color="#4A6070", width=1.8, dash="dash"),
        ))
        fig_traj.add_trace(go.Scatter(
            x=horizons, y=path_user, name="Kịch bản Đang mô phỏng",
            mode="lines+markers+text",
            line=dict(color="#0B5D69", width=3.5),
            marker=dict(size=9),
            text=[f"{v:.2f}%" for v in path_user],
            textposition="top center",
        ))
        fig_traj.add_hline(y=3.0, line_dash="dash", line_color="#C43B2B", annotation_text="Trần NHNN 3.0%")
        fig_traj.update_layout(
            title=f"Quỹ đạo Nợ xấu Tích lũy 4 Quý (Dự báo đệ quy OLS No-NVB — {selected_bank})",
            yaxis=dict(title="Tỷ lệ NPL (%)", gridcolor="#E8EDF1", rangemode="tozero"),
            xaxis=dict(title="Chân trời Dự báo"),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            height=320,
            margin=dict(l=45, r=25, t=65, b=35),
        )
        st.plotly_chart(fig_traj, width="stretch")

    # Bảng Stress Testing toàn hệ thống theo cụm (khớp step_08)
    with st.expander("Xem Ma trận Stress Testing Thuần Vĩ mô trên 26 NH lành mạnh & 3 Cụm chính"):
        entities = {
            "26 NH Lành mạnh (Toàn ngành)": df_clust[df_clust["Bank"] != "NVB"].mean(numeric_only=True),
            "Cụm 0: Trụ cột Big 4 & SHB": df_clust[df_clust["Cluster_K4"] == 0].mean(numeric_only=True),
            "Cụm 2: Tư nhân Bán lẻ": df_clust[df_clust["Cluster_K4"] == 2].mean(numeric_only=True),
            "Cụm 1: NHTM Nhỏ & Trung bình": df_clust[df_clust["Cluster_K4"] == 1].mean(numeric_only=True),
        }
        scen_cfg = {
            "Phục hồi (Favorable)": (3.0, 7.5, 102.0, 15.0, +0.3, +1.5, -5.0, -3.0),
            "Cơ sở (Baseline)": (3.5, 6.5, 103.5, 35.0, 0.0, 0.0, 0.0, 0.0),
            "Căng thẳng (Adverse Stress)": (5.5, 3.5, 105.5, 85.0, -0.5, -1.5, +10.0, +6.0),
        }
        mat_rows = []
        for ename, es in entities.items():
            for sname, (cg, gdp, cpi, tui, droa, dcar, dldr, dcir) in scen_cfg.items():
                r_ent = _build_row(
                    float(es["NPL"] * 100),
                    max(0.0, float(es["ROA"] * 100) + droa),
                    max(4.0, float(es["CAR"] * 100) + dcar),
                    min(120.0, float(es["LDR"] * 100) + dldr),
                    min(90.0, float(es["CIR"] * 100) + dcir),
                    cg, gdp, cpi, tui, float(es["SIZE"]),
                )
                q1_e, lo_e, hi_e, path_e = predict_horizon(ols_model, r_ent, steps=4)
                mat_rows.append({
                    "Nhóm ngân hàng": ename,
                    "Kịch bản": sname,
                    "NPL Gốc (%)": float(es["NPL"] * 100),
                    "Dự báo 1Q t+1 (%)": q1_e,
                    "KTC 95%": f"[{lo_e:.2f}% – {hi_e:.2f}%]",
                    "Tích lũy 4Q t+4 (%)": path_e[-1],
                })
        df_mat = pd.DataFrame(mat_rows)
        st.dataframe(
            df_mat.style.format({
                "NPL Gốc (%)": "{:.2f}%",
                "Dự báo 1Q t+1 (%)": "{:.2f}%",
                "Tích lũy 4Q t+4 (%)": "{:.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

# ==============================================================================
# TAB 4: ĐÁNH GIÁ MÔ HÌNH & TẬP TEST ĐỘC LẬP (2024Q2 - 2024Q4)
# ==============================================================================
with tab4:
    st.subheader("Đánh giá Đa mô hình trên Tập Test Độc lập (2024Q2 – 2024Q4)")

    scope_choice = st.radio(
        "Góc nhìn đánh giá tập kiểm thử:",
        ["Toàn bộ 81 quan sát Test (gồm ngoại lệ NVB)", "26 Ngân hàng lành mạnh (78 quan sát, loại NVB)"],
        horizontal=True,
    )
    df_eval = metrics_81 if "81" in scope_choice else metrics_78

    col_m1, col_m2 = st.columns([1.2, 1.0])
    with col_m1:
        fig_eval = go.Figure(go.Bar(
            x=df_eval["R² Test"],
            y=df_eval["Mô hình"],
            orientation="h",
            marker_color=["#0B5D69" if i == 0 else "#4A6070" if i < 4 else "#94A3B8" for i in range(len(df_eval))],
            text=[f"R² = {r:.4f} | MAE = {m:.3f}%" for r, m in zip(df_eval["R² Test"], df_eval["MAE (%)"])],
            textposition="outside",
        ))
        fig_eval.update_layout(
            title=f"Xếp hạng R² trên {scope_choice}",
            xaxis=dict(title="Hệ số xác định R² (Tập Test)", range=[min(0, df_eval["R² Test"].min() - 0.1), 1.18], gridcolor="#E8EDF1"),
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=400,
            margin=dict(l=20, r=40, t=50, b=35),
        )
        st.plotly_chart(fig_eval, width="stretch")

    with col_m2:
        st.markdown("#### Bảng Chỉ số Sai số Chi tiết")
        st.dataframe(
            df_eval.style.format({
                "R² Test": "{:.4f}",
                "MAE (%)": "{:.4f}%",
                "RMSE (%)": "{:.4f}%",
                "MAPE (%)": "{:.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

    st.markdown("---")
    col_sc, col_hc3 = st.columns([1.15, 1.0])

    with col_sc:
        st.markdown("#### Thực tế vs. Dự báo trên Tập Test (2024Q2 – 2024Q4)")
        model_col_map = {
            "OLS Đa biến (26 NH - loại NVB)": "Pred_OLS_NoNVB",
            "Panel AR(1) (26 NH - loại NVB)": "Pred_Panel_AR1_NoNVB",
            "OLS Đa biến (27 NH - có NVB)": "Pred_OLS",
        }
        chosen_pred_label = st.selectbox("Chọn mô hình đối chiếu:", list(model_col_map.keys()))
        pred_col = model_col_map[chosen_pred_label]

        df_tp = df_test_pred.copy()
        if "78" in scope_choice:
            df_tp = df_tp[df_tp["Bank"] != "NVB"]

        max_axis = float(max(df_tp["Target_NPL_next"].max(), df_tp[pred_col].max()) * 100.0) * 1.08
        fig_avp = px.scatter(
            df_tp.assign(
                Actual_Pct=df_tp["Target_NPL_next"] * 100,
                Pred_Pct=df_tp[pred_col] * 100,
                Selected=np.where(df_tp["Bank"] == selected_bank, selected_bank, "NH khác"),
            ),
            x="Actual_Pct",
            y="Pred_Pct",
            color="Selected",
            color_discrete_map={selected_bank: "#C43B2B", "NH khác": "#0B5D69"},
            hover_data={"Bank": True, "Time": True, "Actual_Pct": ":.2f", "Pred_Pct": ":.2f", "Selected": False},
            labels={"Actual_Pct": "NPL Thực tế quý t+1 (%)", "Pred_Pct": "NPL Dự báo (%)"},
            height=380,
        )
        fig_avp.add_trace(go.Scatter(
            x=[0, max_axis], y=[0, max_axis], mode="lines",
            line=dict(color="#4A6070", dash="dash", width=1.5), name="Đường 45° (Dự báo hoàn hảo)",
        ))
        fig_avp.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig_avp, width="stretch")

    with col_hc3:
        st.markdown("#### Kiểm định Hệ số HC3 (Mô hình OLS No-NVB)")
        st.caption("3 tín hiệu cảnh báo sớm ngoài quán tính NPL_t đều có ý nghĩa thống kê chặt ở mức p_HC3 < 0.02: TUI, CPI và Credit_Growth (QoQ).")
        st.dataframe(
            df_hc3.style.format({
                "Hệ số B": "{:+.5f}",
                "SE (HC3)": "{:.5f}",
                "t-stat (HC3)": "{:+.3f}",
                "p-value (HC3)": "{:.5f}",
                "Std Beta": "{:+.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#4A6070; font-size:12px;'>"
    "Đồ án Môn học Phân tích Dữ liệu (DA - SGU) | Dữ liệu kiểm toán thực tế Data.xlsx (27 NHTM, 2018Q1–2024Q4)"
    "</p>",
    unsafe_allow_html=True,
)
