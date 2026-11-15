"""
ĐỒ ÁN PHÂN TÍCH DỮ LIỆU TÀI CHÍNH NGÂN HÀNG - DA - SGU PIPELINE
HỆ THỐNG PHÂN TÍCH SỨC KHỎE TÀI CHÍNH & CẢNH BÁO SỚM NỢ XẤU 27 NHTM VIỆT NAM
(Streamlit Interactive Web Application)
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="VN Banking Risk & Clustering Dashboard | DA - SGU",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Đường dẫn dữ liệu
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "clean_data.csv")
DATA_CLUSTERED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_clustered_results.csv")
DATA_TRANSFORMED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_transformed_unscaled.csv")

@st.cache_data
def load_all_data():
    df_clean = pd.read_csv(DATA_CLEAN_PATH)
    df_clust = pd.read_csv(DATA_CLUSTERED_PATH)
    df_trans = pd.read_csv(DATA_TRANSFORMED_PATH)
    return df_clean, df_clust, df_trans

@st.cache_resource
def load_trained_ols_model(df_trans):
    train = df_trans[df_trans['Split_Set'] == 'Train']
    features_ols = ['NPL', 'ROA', 'CAR', 'LDR', 'CIR', 'SIZE', 'Credit_Growth', 'GDP', 'CPI', 'TUI', 'Macro_Regime_COVID', 'Macro_Regime_Post_COVID']
    X_train = sm.add_constant(train[features_ols], has_constant='add')
    y_train = train['Target_NPL_next']
    model = sm.OLS(y_train, X_train).fit()
    return model, features_ols

df_clean, df_clust, df_trans = load_all_data()
ols_model, features_ols = load_trained_ols_model(df_trans)

# Tiêu đề Dashboard
st.markdown("""
<div style='background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); padding: 22px; border-radius: 12px; margin-bottom: 20px; color: white;'>
    <h2 style='margin:0; font-weight: 800; font-size: 26px;'>🏦 BẢNG ĐIỀU KHIỂN ĐÁNH GIÁ SỨC KHỎE TÀI CHÍNH & CẢNH BÁO SỚM NỢ XẤU NHTM VIỆT NAM</h2>
    <p style='margin: 5px 0 0 0; opacity: 0.9; font-size: 15px;'>Đồ án Môn học Phân tích Dữ liệu (DA - SGU) | Bộ dữ liệu 27 Ngân hàng Thương mại (2018Q1 - 2024Q4)</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/e/ea/Logo_SGU.png", width=90)
st.sidebar.markdown("### ⚙️ BỘ LỌC ĐIỀU HÀNH")

all_banks = sorted(df_clean['Bank'].unique())
selected_bank = st.sidebar.selectbox("Chọn Ngân hàng Thương mại:", all_banks, index=all_banks.index('VCB'))

# Thông tin ngân hàng đang chọn
bank_info = df_clust[df_clust['Bank'] == selected_bank].iloc[0]
st.sidebar.markdown(f"""
<div style='background-color: #f0f4f8; padding: 12px; border-radius: 8px; border-left: 5px solid #1e3c72; margin-bottom: 15px;'>
    <p style='margin:0; font-weight: bold; color: #1e3c72; font-size: 14px;'>Mã NH: {selected_bank}</p>
    <p style='margin:2px 0; font-size: 13px;'><b>Phân cụm:</b> {bank_info['Cluster_Name_K4']}</p>
    <p style='margin:2px 0; font-size: 13px;'><b>Tổng tài sản TB:</b> {bank_info['Size_Abs']:,.0f} Tỷ VNĐ</p>
    <p style='margin:2px 0; font-size: 13px;'><b>Quán tính Nợ xấu (ρ):</b> {bank_info['rho_NPL']:.4f}</p>
</div>
""", unsafe_allow_html=True)

# Bộ lọc thời gian
time_options = ["Toàn bộ giai đoạn (2018 - 2024)", "Trước COVID (2018Q1 - 2019Q4)", "Trong COVID (2020Q1 - 2021Q4)", "Hậu COVID (2022Q1 - 2024Q4)"]
selected_regime = st.sidebar.radio("Giai đoạn phân tích:", time_options)

# Lọc dữ liệu theo ngân hàng và giai đoạn
df_b = df_clean[df_clean['Bank'] == selected_bank].sort_values('Time').copy()
if selected_regime == "Trước COVID (2018Q1 - 2019Q4)":
    df_b = df_b[df_b['Macro_Regime'] == 'Pre_COVID']
elif selected_regime == "Trong COVID (2020Q1 - 2021Q4)":
    df_b = df_b[df_b['Macro_Regime'] == 'COVID']
elif selected_regime == "Hậu COVID (2022Q1 - 2024Q4)":
    df_b = df_b[df_b['Macro_Regime'] == 'Post_COVID']

# Giao diện chính với 3 Tabs
tab1, tab2, tab3 = st.tabs([
    "📊 TAB 1: BẢNG ĐIỂM KPI & XU HƯỚNG TÀI CHÍNH", 
    "🎯 TAB 2: KHÔNG GIAN GOM CỤM & PCA 2D", 
    "🔮 TAB 3: DỰ BÁO SỚM & STRESS TESTING NỢ XẤU"
])

# ==============================================================================
# TAB 1: KPI SCORECARD & COMBO CHART
# ==============================================================================
with tab1:
    st.subheader(f"📈 Hồ sơ Tài chính & Xu hướng Tín dụng: {selected_bank}")
    
    # KPI Scorecard
    latest_q = df_b.iloc[-1]
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    col1.metric("Tỷ lệ Nợ xấu NPL", f"{latest_q['NPL']*100:.2f}%", 
                delta=f"{(latest_q['NPL'] - df_b.iloc[-2]['NPL'])*100:+.2f}% quý trước" if len(df_b) > 1 else None, delta_color="inverse")
    col2.metric("Tỷ suất sinh lời ROA", f"{latest_q['ROA']*100:.2f}%", 
                delta=f"{(latest_q['ROA'] - df_b.iloc[-2]['ROA'])*100:+.2f}%" if len(df_b) > 1 else None)
    col3.metric("Tỷ suất sinh lời ROE", f"{latest_q['ROE']*100:.2f}%", 
                delta=f"{(latest_q['ROE'] - df_b.iloc[-2]['ROE'])*100:+.2f}%" if len(df_b) > 1 else None)
    col4.metric("Bộ đệm Vốn CAR", f"{latest_q['CAR']*100:.2f}%")
    col5.metric("Tỷ lệ Cho vay LDR", f"{latest_q['LDR']*100:.2f}%")
    col6.metric("Chi phí Vận hành CIR", f"{latest_q['CIR']*100:.2f}%", delta_color="inverse")

    st.markdown("---")

    # Combo Chart: ROA/ROE dạng Cột + NPL dạng Đường
    col_chart, col_bench = st.columns([1.5, 1.0])

    with col_chart:
        fig_combo = go.Figure()
        fig_combo.add_trace(go.Bar(
            x=df_b['Time'], y=df_b['ROA']*100, name='ROA (%)',
            marker_color='#2ca02c', opacity=0.75, yaxis='y1'
        ))
        fig_combo.add_trace(go.Bar(
            x=df_b['Time'], y=df_b['ROE']*100, name='ROE (%)',
            marker_color='#1f77b4', opacity=0.55, yaxis='y1'
        ))
        fig_combo.add_trace(go.Scatter(
            x=df_b['Time'], y=df_b['NPL']*100, name='NPL (%)',
            mode='lines+markers', line=dict(color='#d62728', width=3),
            marker=dict(size=8, symbol='diamond'), yaxis='y2'
        ))
        fig_combo.add_hline(y=3.0, line_dash="dash", line_color="red", yref='y2',
                            annotation_text="Ngưỡng Nợ xấu 3.0%", annotation_position="top right")

        fig_combo.update_layout(
            title=f"<b>Biểu đồ Combo: Sinh lời (ROA/ROE) & Nợ xấu (NPL) - {selected_bank}</b>",
            xaxis_title="Quý hoạt động (Time)",
            yaxis=dict(title="Tỷ suất Sinh lời (%)", side="left", showgrid=False),
            yaxis2=dict(title="Tỷ lệ Nợ xấu NPL (%)", side="right", overlaying='y', showgrid=True),
            legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.7)'),
            height=450, margin=dict(l=40, r=40, t=50, b=40)
        )
        st.plotly_chart(fig_combo, use_container_width=True)

    with col_bench:
        # Radar Chart so sánh với Trung vị ngành
        ind_median = df_clean.groupby('Bank')[['ROA', 'ROE', 'CAR', 'LDR', 'CIR', 'NPL']].mean().median()
        b_avg = df_clust[df_clust['Bank'] == selected_bank][['ROA', 'ROE', 'CAR', 'LDR', 'CIR', 'NPL']].iloc[0]

        categories = ['ROA', 'ROE', 'CAR', 'LDR', 'CIR (Đảo)', 'NPL (Đảo)']
        # Chuẩn hóa để vẽ Radar cân xứng
        val_bank = [
            b_avg['ROA']*100, b_avg['ROE']*100, b_avg['CAR']*100, 
            b_avg['LDR']*100, max(0, 100 - b_avg['CIR']*100), max(0, 10 - b_avg['NPL']*100)
        ]
        val_ind = [
            ind_median['ROA']*100, ind_median['ROE']*100, ind_median['CAR']*100, 
            ind_median['LDR']*100, max(0, 100 - ind_median['CIR']*100), max(0, 10 - ind_median['NPL']*100)
        ]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=val_bank, theta=categories, fill='toself', name=selected_bank, line_color='#1f77b4'))
        fig_radar.add_trace(go.Scatterpolar(r=val_ind, theta=categories, fill='toself', name='Trung vị Ngành', line_color='#ff7f0e', opacity=0.6))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, max(val_bank + val_ind) * 1.15])),
            title=f"<b>Radar So sánh Năng lực Tài chính với Ngành</b>",
            height=450, margin=dict(l=40, r=40, t=50, b=40)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

# ==============================================================================
# TAB 2: CLUSTERING EXPLORER & PCA 2D
# ==============================================================================
with tab2:
    st.subheader("🎯 Không gian Phân cụm Sức khỏe Ngân hàng (PCA 2D)")
    st.markdown("""
    Phân cụm 27 NHTM dựa trên không gian 8 biến chuẩn hóa (`SIZE`, `ROA`, `ROE`, `CAR`, `LDR`, `CIR`, `NPL` và biến động học quán tính `rho_NPL`).
    Hai thành phần chính **PC1 (Sức khỏe & Quy mô)** và **PC2 (Đệm vốn & Quán tính nợ)** giải thích **69.49%** phương sai dữ liệu.
    """)

    col_pca, col_table = st.columns([1.4, 1.0])

    with col_pca:
        fig_pca = px.scatter(
            df_clust, x='PC1', y='PC2', color='Cluster_Name_K4',
            hover_name='Bank', text='Bank',
            size='Size_Abs', size_max=32,
            title="<b>Bản đồ Vị thế 27 NHTM trên Mặt phẳng PCA 2D</b>",
            color_discrete_map={
                'Cụm 0: Trụ cột Quy mô lớn (Big 4 & SHB)': '#2b5c8f',
                'Cụm 2: Tư nhân Bán lẻ Năng động & Sinh lời cao': '#2ca02c',
                'Cụm 1: NHTM Quy mô Nhỏ & Trung bình': '#ff7f0e',
                'Cụm 3: Ngân hàng Tái cơ cấu (Ngoại lệ NVB)': '#d62728'
            },
            height=540
        )
        # Làm nổi bật ngân hàng đang chọn
        b_sel = df_clust[df_clust['Bank'] == selected_bank].iloc[0]
        fig_pca.add_trace(go.Scatter(
            x=[b_sel['PC1']], y=[b_sel['PC2']],
            mode='markers+text',
            marker=dict(size=22, color='yellow', symbol='star', line=dict(color='black', width=2)),
            text=[f"★ {selected_bank}"], textposition="top center",
            name=f"Đang chọn: {selected_bank}"
        ))
        fig_pca.update_traces(textposition='bottom center', textfont=dict(size=10, family="bold"))
        fig_pca.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5))
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_table:
        st.markdown("#### 📋 Hồ sơ 4 Cụm Ngân hàng (Cấu hình k = 4)")
        cluster_summary = df_clust.groupby('Cluster_Name_K4').agg(
            Số_NH=('Bank', 'count'),
            Tổng_TS_TB=('Size_Abs', 'mean'),
            ROA_TB=('ROA', lambda x: x.mean() * 100),
            NPL_TB=('NPL', lambda x: x.mean() * 100),
            CAR_TB=('CAR', lambda x: x.mean() * 100),
            rho_TB=('rho_NPL', 'mean')
        ).reset_index()

        st.dataframe(
            cluster_summary.style.format({
                'Tổng_TS_TB': '{:,.0f} Tỷ',
                'ROA_TB': '{:.2f}%',
                'NPL_TB': '{:.2f}%',
                'CAR_TB': '{:.2f}%',
                'rho_TB': '{:.2f}'
            }),
            use_container_width=True, hide_index=True
        )

        st.markdown(f"**Danh sách các ngân hàng trong cùng cụm với {selected_bank}:**")
        same_cluster_banks = df_clust[df_clust['Cluster_K4'] == bank_info['Cluster_K4']]['Bank'].tolist()
        st.info(f"🏷️ `{', '.join(same_cluster_banks)}`")

# ==============================================================================
# TAB 3: INTERACTIVE NPL PREDICTOR & STRESS TESTING
# ==============================================================================
with tab3:
    st.subheader("🔮 Mô phỏng & Dự báo Sớm Rủi ro Nợ xấu Quý Tiếp theo (NPL t+1)")
    st.markdown("Người dùng có thể chọn các nút Kịch bản có sẵn hoặc tự do điều chỉnh các thanh trượt bên dưới:")

    # Nút kịch bản định sẵn
    sc_col1, sc_col2, sc_col3 = st.columns(3)
    preset_baseline = sc_col1.button("🟢 Kịch bản Cơ sở (Baseline)", use_container_width=True)
    preset_stress = sc_col2.button("🔴 Kịch bản Căng thẳng (Adverse Stress)", use_container_width=True)
    preset_favorable = sc_col3.button("🟡 Kịch bản Phục hồi (Favorable)", use_container_width=True)

    # Khởi tạo mặc định
    default_npl = float(latest_q['NPL'] * 100)
    default_roa = float(latest_q['ROA'] * 100)
    default_car = float(latest_q['CAR'] * 100)
    default_ldr = float(latest_q['LDR'] * 100)
    default_cir = float(latest_q['CIR'] * 100)
    default_gdp = 6.5
    default_cpi = 103.5
    default_tui = 35.0

    if preset_stress:
        default_npl *= 1.25
        default_roa -= 0.5
        default_car -= 1.5
        default_ldr += 10.0
        default_cir += 6.0
        default_gdp = 3.5
        default_cpi = 104.5
        default_tui = 75.0
    elif preset_favorable:
        default_npl *= 0.85
        default_roa += 0.4
        default_car += 2.0
        default_ldr -= 5.0
        default_cir -= 3.0
        default_gdp = 7.5
        default_cpi = 102.5
        default_tui = 20.0

    st.markdown("#### 🎛️ Bảng Tham số Đầu vào (Nội tại Ngân hàng & Vĩ mô):")
    p_col1, p_col2, p_col3 = st.columns(3)

    with p_col1:
        in_npl = st.slider("Tỷ lệ Nợ xấu Hiện tại NPL (%)", 0.1, 15.0, float(np.clip(default_npl, 0.1, 15.0)), step=0.05)
        in_roa = st.slider("Tỷ suất Sinh lời ROA (%)", -1.0, 5.0, float(np.clip(default_roa, -1.0, 5.0)), step=0.05)
        in_car = st.slider("Hệ số An toàn Vốn CAR (%)", 3.0, 20.0, float(np.clip(default_car, 3.0, 20.0)), step=0.1)

    with p_col2:
        in_ldr = st.slider("Tỷ lệ Dư nợ/Huy động LDR (%)", 50.0, 120.0, float(np.clip(default_ldr, 50.0, 120.0)), step=0.5)
        in_cir = st.slider("Tỷ lệ Chi phí Hoạt động CIR (%)", 15.0, 95.0, float(np.clip(default_cir, 15.0, 95.0)), step=0.5)
        in_credit = st.slider("Tăng trưởng Tín dụng Ngành (%)", 0.0, 30.0, 14.0, step=0.5)

    with p_col3:
        in_gdp = st.slider("Tăng trưởng Kinh tế GDP (%)", 1.0, 10.0, float(default_gdp), step=0.1)
        in_cpi = st.slider("Chỉ số Giá Tiêu dùng CPI (%)", 98.0, 110.0, float(default_cpi), step=0.1)
        in_tui = st.slider("Bất định Tin tức TUI (Bài/Quý)", 5.0, 120.0, float(default_tui), step=1.0)

    # Dự báo với statsmodels
    row_pred = {
        'const': 1.0,
        'NPL': in_npl / 100.0,
        'ROA': in_roa / 100.0,
        'CAR': in_car / 100.0,
        'LDR': in_ldr / 100.0,
        'CIR': in_cir / 100.0,
        'SIZE': bank_info['SIZE'],
        'Credit_Growth': in_credit / 100.0,
        'GDP': in_gdp / 100.0,
        'CPI': in_cpi,
        'TUI': in_tui,
        'Macro_Regime_COVID': 0,
        'Macro_Regime_Post_COVID': 1
    }

    pred_res = ols_model.get_prediction(pd.DataFrame([row_pred])).summary_frame(alpha=0.05)
    pred_val = pred_res['mean'].values[0] * 100
    ci_low = max(0.0, pred_res['mean_ci_lower'].values[0] * 100)
    ci_up = pred_res['mean_ci_upper'].values[0] * 100

    st.markdown("---")
    st.markdown("### 🎯 KẾT QUẢ DỰ BÁO TỶ LỆ NỢ XẤU QUÝ TIẾP THEO:")

    res_col1, res_col2 = st.columns([1.2, 1.0])

    with res_col1:
        if pred_val < 1.5:
            badge_html = f"<div style='background-color:#d4edda; color:#155724; padding:16px; border-radius:10px; border-left:8px solid #28a745;'>" \
                         f"<h2 style='margin:0;'>🟢 VÙNG AN TOÀN CAO: {pred_val:.2f}%</h2>" \
                         f"<p style='margin:5px 0 0 0;'>Khoảng tin cậy 95%: <b>[{ci_low:.2f}% - {ci_up:.2f}%]</b> | Tỷ lệ nợ xấu duy trì ở mức tối ưu ngành.</p></div>"
        elif pred_val <= 3.0:
            badge_html = f"<div style='background-color:#fff3cd; color:#856404; padding:16px; border-radius:10px; border-left:8px solid #ffc107;'>" \
                         f"<h2 style='margin:0;'>🟡 VÙNG CẦN CHÚ Ý: {pred_val:.2f}%</h2>" \
                         f"<p style='margin:5px 0 0 0;'>Khoảng tin cậy 95%: <b>[{ci_low:.2f}% - {ci_up:.2f}%]</b> | Nợ xấu có dấu hiệu gia tăng nhưng vẫn dưới ngưỡng trần quy định của NHNN.</p></div>"
        else:
            badge_html = f"<div style='background-color:#f8d7da; color:#721c24; padding:16px; border-radius:10px; border-left:8px solid #dc3545;'>" \
                         f"<h2 style='margin:0;'>🔴 VÙNG BÁO ĐỘNG ĐỎ: {pred_val:.2f}%</h2>" \
                         f"<p style='margin:5px 0 0 0;'>Khoảng tin cậy 95%: <b>[{ci_low:.2f}% - {ci_up:.2f}%]</b> | Vượt ngưỡng an toàn 3.0% của NHNN! Cần lập tức trích lập dự phòng bổ sung.</p></div>"
        st.markdown(badge_html, unsafe_allow_html=True)

    with res_col2:
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = pred_val,
            title = {'text': "Thước đo Rủi ro Tín dụng NPL (%)"},
            gauge = {
                'axis': {'range': [0, 8]},
                'bar': {'color': "#1f77b4"},
                'steps': [
                    {'range': [0, 1.5], 'color': "#d4edda"},
                    {'range': [1.5, 3.0], 'color': "#fff3cd"},
                    {'range': [3.0, 8.0], 'color': "#f8d7da"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 3.0
                }
            }
        ))
        fig_gauge.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("<p style='text-align:center; color:gray; font-size:12px;'>Đồ án Môn học Phân tích Dữ liệu (DA - SGU) | Giảng viên hướng dẫn & Nhóm sinh viên thực hiện | Dữ liệu kiểm toán thực tế Data.xlsx</p>", unsafe_allow_html=True)
