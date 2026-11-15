"""
DỰ ÁN PHÂN TÍCH DỮ LIỆU TÀI CHÍNH NGÂN HÀNG - DA - SGU PIPELINE
BƯỚC 08: ĐÁNH GIÁ TỔNG HỢP MÔ HÌNH, DỰ BÁO KỊCH BẢN STRESS TESTING & ĐÓNG GÓI BÁO CÁO

Mục tiêu:
1. Trình bày chi tiết công thức toán học và bảng chỉ số toàn diện (TSS, ESS, R2, Adj R2, AIC, BIC, MAE, RMSE, MAPE).
2. Viết phương trình hồi quy tối ưu với hệ số 4 chữ số thập phân, trích xuất Standardized Beta (Beta chuẩn hóa)
   và diễn giải kinh tế lượng không dùng từ 'nhân quả' trên dữ liệu quan sát.
3. Chạy dự báo thực nghiệm 3 kịch bản Stress Testing (Baseline, Adverse Stress, Favorable) kèm Khoảng tin cậy 95%
   cho toàn ngành và từng cụm ngân hàng (Big 4, Bán lẻ tư nhân, Nhỏ/Trung bình).
4. Xuất biểu đồ chuẩn 300 DPI: fig_15_scenario_forecast_intervals.png.
5. Thực hiện kiểm thử tự động toàn bộ kết quả.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso

warnings.filterwarnings('ignore')

# Thiết lập visual theme
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Thư mục làm việc
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "clean_data.csv")
DATA_TRANSFORMED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_transformed_unscaled.csv")
DATA_CLUSTERED_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_clustered_results.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "step_08_evaluation_report.md")

os.makedirs(FIGURES_DIR, exist_ok=True)


def load_and_prepare_data():
    df_trans = pd.read_csv(DATA_TRANSFORMED_PATH)
    df_clust = pd.read_csv(DATA_CLUSTERED_PATH)
    train = df_trans[df_trans['Split_Set'] == 'Train'].copy()
    val = df_trans[df_trans['Split_Set'] == 'Val'].copy()
    test = df_trans[df_trans['Split_Set'] == 'Test'].copy()
    return df_trans, df_clust, train, val, test


def compute_all_model_metrics(train, test):
    """
    Tính toán bảng đối chiếu toàn diện các chỉ số toán học chuẩn DA - SGU cho tất cả các mô hình.
    """
    y_train = train['Target_NPL_next'].values
    y_test = test['Target_NPL_next'].values
    n_test = len(y_test)
    y_test_bar = np.mean(y_test)
    tss_test = np.sum((y_test - y_test_bar)**2)

    # 1. Baseline Mean
    y_pred_mean = np.full(n_test, np.mean(y_train))
    
    # 2. Baseline Naive (y_t)
    y_pred_naive = test['NPL'].values

    # 3. OLS VIF-Optimized Model (12 features)
    features_ols = ['NPL', 'ROA', 'CAR', 'LDR', 'CIR', 'SIZE', 'Credit_Growth', 'GDP', 'CPI', 'TUI', 'Macro_Regime_COVID', 'Macro_Regime_Post_COVID']
    X_train_ols = sm.add_constant(train[features_ols], has_constant='add')
    X_test_ols = sm.add_constant(test[features_ols], has_constant='add')
    ols_model = sm.OLS(train['Target_NPL_next'], X_train_ols).fit()
    y_pred_ols = ols_model.predict(X_test_ols).values

    # 4. Ridge & Lasso
    scaler_x = (train[features_ols] - train[features_ols].mean()) / train[features_ols].std()
    scaler_x_test = (test[features_ols] - train[features_ols].mean()) / train[features_ols].std()
    
    ridge = Ridge(alpha=1.0).fit(scaler_x, train['Target_NPL_next'])
    y_pred_ridge = ridge.predict(scaler_x_test)

    lasso = Lasso(alpha=0.0001, random_state=42).fit(scaler_x, train['Target_NPL_next'])
    y_pred_lasso = lasso.predict(scaler_x_test)

    # 5. Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42).fit(train[features_ols], train['Target_NPL_next'])
    y_pred_rf = rf.predict(test[features_ols])

    # 6. Panel AR(1) Toàn bộ
    X_train_ar_full = sm.add_constant(train['NPL'], has_constant='add')
    X_test_ar = sm.add_constant(test['NPL'], has_constant='add')
    panel_ar_full = sm.OLS(train['Target_NPL_next'], X_train_ar_full).fit()
    y_pred_panel_full = panel_ar_full.predict(X_test_ar).values

    # 7. Panel AR(1) Loại trừ NVB
    train_no_nvb = train[train['Bank'] != 'NVB']
    X_train_no_nvb = sm.add_constant(train_no_nvb['NPL'], has_constant='add')
    panel_ar_no_nvb = sm.OLS(train_no_nvb['Target_NPL_next'], X_train_no_nvb).fit()
    y_pred_panel_no_nvb = panel_ar_no_nvb.predict(X_test_ar).values

    models_dict = {
        '1. Mean Baseline': y_pred_mean,
        '2. Naive Baseline (y_{t+1} = y_t)': y_pred_naive,
        '3. Hồi quy Đa biến OLS Tối ưu': y_pred_ols,
        '4. Hồi quy Ridge (L2 Penalty)': y_pred_ridge,
        '5. Hồi quy Lasso (L1 Penalty)': y_pred_lasso,
        '6. Random Forest Regressor': y_pred_rf,
        '7. Panel AR(1) Toàn bộ (27 NH)': y_pred_panel_full,
        '8. Panel AR(1) Loại trừ NVB': y_pred_panel_no_nvb,
    }

    results = []
    for name, pred in models_dict.items():
        ess = np.sum((y_test - pred)**2)
        r2 = 1.0 - (ess / tss_test)
        mae = mean_absolute_error(y_test, pred)
        rmse = root_mean_squared_error(y_test, pred)
        mape = np.mean(np.abs((y_test - pred) / y_test)) * 100
        
        results.append({
            'Mô hình': name,
            'TSS': tss_test,
            'ESS': ess,
            'R2 Test': r2,
            'MAE (%)': mae * 100,
            'RMSE (%)': rmse * 100,
            'MAPE (%)': mape
        })

    metrics_df = pd.DataFrame(results)
    return metrics_df, ols_model, features_ols


def calculate_standardized_betas(ols_model, train, features_ols):
    """
    Tính hệ số beta chuẩn hóa: Beta* = Beta * (s_X / s_Y)
    để so sánh mức độ liên kết tương đối giữa các biến.
    """
    s_y = train['Target_NPL_next'].std()
    betas_std = {}
    coefs = ols_model.params
    pvals = ols_model.pvalues
    bse = ols_model.bse

    for feat in features_ols:
        s_x = train[feat].std()
        beta_raw = coefs[feat]
        beta_star = beta_raw * (s_x / s_y)
        betas_std[feat] = {
            'Coef_Raw': beta_raw,
            'Std_Err': bse[feat],
            't_stat': ols_model.tvalues[feat],
            'p_value': pvals[feat],
            'Std_Beta': beta_star,
            'Abs_Std_Beta': abs(beta_star)
        }

    df_betas = pd.DataFrame(betas_std).T.sort_values('Abs_Std_Beta', ascending=False)
    return df_betas


def run_scenario_stress_testing(ols_model, df_clust):
    """
    Dự báo thực nghiệm 3 kịch bản:
    1. Baseline Scenario
    2. Adverse Stress Test Scenario
    3. Favorable Scenario
    Áp dụng cho Toàn hệ thống và từng phân cụm ngân hàng (Big 4, Bán lẻ, Nhỏ).
    """
    # Giá trị đặc trưng trung bình theo từng cụm k=4
    c0 = df_clust[df_clust['Cluster_K4'] == 0].mean(numeric_only=True)  # Big 4
    c2 = df_clust[df_clust['Cluster_K4'] == 2].mean(numeric_only=True)  # Bán lẻ tư nhân
    c1 = df_clust[df_clust['Cluster_K4'] == 1].mean(numeric_only=True)  # Nhỏ & trung bình
    c_all = df_clust.mean(numeric_only=True)                           # Toàn ngành

    entities = {
        'Toàn ngành (Hệ thống)': c_all,
        'Cụm 0: Trụ cột Big 4': c0,
        'Cụm 2: Tư nhân Bán lẻ': c2,
        'Cụm 1: NHTM Nhỏ/TB': c1
    }

    scenarios_def = {
        'Cơ sở (Baseline)': {
            'macro_mod': {'GDP': 0.065, 'CPI': 103.5, 'TUI': 35.0, 'Credit_Growth': 0.14},
            'bank_shift': {'npl_mult': 1.0, 'car_diff': 0.0, 'roa_diff': 0.0, 'ldr_diff': 0.0, 'cir_diff': 0.0}
        },
        'Căng thẳng (Adverse Stress)': {
            'macro_mod': {'GDP': 0.035, 'CPI': 104.5, 'TUI': 75.0, 'Credit_Growth': 0.08},
            'bank_shift': {'npl_mult': 1.25, 'car_diff': -0.015, 'roa_diff': -0.005, 'ldr_diff': 0.10, 'cir_diff': 0.06}
        },
        'Phục hồi (Favorable)': {
            'macro_mod': {'GDP': 0.075, 'CPI': 102.5, 'TUI': 20.0, 'Credit_Growth': 0.16},
            'bank_shift': {'npl_mult': 0.85, 'car_diff': 0.020, 'roa_diff': 0.004, 'ldr_diff': -0.05, 'cir_diff': -0.03}
        }
    }

    forecast_results = []

    for ent_name, ent_series in entities.items():
        base_npl = ent_series['NPL']
        base_roa = ent_series['ROA']
        base_car = ent_series['CAR']
        base_ldr = ent_series['LDR']
        base_cir = ent_series['CIR']
        base_size = ent_series['SIZE']

        for scen_name, scen_params in scenarios_def.items():
            b_shift = scen_params['bank_shift']
            m_mod = scen_params['macro_mod']

            row_exog = {
                'const': 1.0,
                'NPL': max(0.005, base_npl * b_shift['npl_mult']),
                'ROA': max(0.0, base_roa + b_shift['roa_diff']),
                'CAR': max(0.04, base_car + b_shift['car_diff']),
                'LDR': min(1.20, base_ldr + b_shift['ldr_diff']),
                'CIR': min(0.90, base_cir + b_shift['cir_diff']),
                'SIZE': base_size,
                'Credit_Growth': m_mod['Credit_Growth'],
                'GDP': m_mod['GDP'],
                'CPI': m_mod['CPI'],
                'TUI': m_mod['TUI'],
                'Macro_Regime_COVID': 0,
                'Macro_Regime_Post_COVID': 1
            }

            df_exog = pd.DataFrame([row_exog])
            pred_res = ols_model.get_prediction(df_exog).summary_frame(alpha=0.05)
            y_mean = pred_res['mean'].values[0]
            ci_low = pred_res['mean_ci_lower'].values[0]
            ci_up = pred_res['mean_ci_upper'].values[0]

            forecast_results.append({
                'Thực thể': ent_name,
                'Kịch bản': scen_name,
                'NPL Hiện tại (%)': row_exog['NPL'] * 100,
                'Dự báo NPL (%)': y_mean * 100,
                'CI 95% Dưới (%)': max(0.0, ci_low * 100),
                'CI 95% Trên (%)': ci_up * 100
            })

    df_scen_res = pd.DataFrame(forecast_results)
    return df_scen_res


def plot_fig_15_stress_test(df_scen_res, save_path):
    """
    Vẽ biểu đồ Hình 15: Kết quả Stress Testing nợ xấu dưới 3 kịch bản kèm khoảng tin cậy 95%.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1.3, 1.0]})

    # Subplot 1: Bar chart có Error Bar (Khoảng tin cậy 95%)
    ax1 = axes[0]
    entities = ['Toàn ngành (Hệ thống)', 'Cụm 0: Trụ cột Big 4', 'Cụm 2: Tư nhân Bán lẻ', 'Cụm 1: NHTM Nhỏ/TB']
    scenarios = ['Phục hồi (Favorable)', 'Cơ sở (Baseline)', 'Căng thẳng (Adverse Stress)']
    scen_colors = {'Phục hồi (Favorable)': '#2ca02c', 'Cơ sở (Baseline)': '#1f77b4', 'Căng thẳng (Adverse Stress)': '#d62728'}

    x_idx = np.arange(len(entities))
    width = 0.25

    for i, sc in enumerate(scenarios):
        sub_sc = df_scen_res[df_scen_res['Kịch bản'] == sc].set_index('Thực thể').loc[entities]
        y_vals = sub_sc['Dự báo NPL (%)'].values
        y_low = sub_sc['CI 95% Dưới (%)'].values
        y_up = sub_sc['CI 95% Trên (%)'].values
        y_err = [y_vals - y_low, y_up - y_vals]

        offset = (i - 1) * width
        bars = ax1.bar(x_idx + offset, y_vals, width, yerr=y_err, capsize=4, 
                       label=sc, color=scen_colors[sc], alpha=0.85, edgecolor='black', linewidth=0.8)

        # Thêm nhãn số
        for b_idx, bar in enumerate(bars):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., h + 0.12, f"{h:.2f}%", 
                     ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax1.axhline(3.0, color='red', linestyle='--', linewidth=1.2, label='Ngưỡng An toàn NHNN (3.0%)')
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([e.replace(': ', '\n') for e in entities], fontsize=9, fontweight='bold')
    ax1.set_ylabel("Tỷ lệ Nợ xấu Dự báo NPL quý tiếp theo (%)", fontsize=10, fontweight='bold')
    ax1.set_title("(A) Dự báo Tỷ lệ Nợ xấu Dưới 3 Kịch bản Vĩ mô kèm Khoảng Tin cậy 95%", fontsize=11, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, linestyle='--', alpha=0.4)

    # Subplot 2: Ma trận Chênh lệch Mức độ Nhạy cảm Rủi ro (Sensitivity Stress Delta)
    ax2 = axes[1]
    pivot_diff = df_scen_res.pivot(index='Thực thể', columns='Kịch bản', values='Dự báo NPL (%)')
    pivot_diff['Căng thẳng - Cơ sở (%)'] = pivot_diff['Căng thẳng (Adverse Stress)'] - pivot_diff['Cơ sở (Baseline)']
    pivot_diff = pivot_diff.loc[entities]

    y_pos = np.arange(len(entities))
    ax2.barh(y_pos, pivot_diff['Căng thẳng - Cơ sở (%)'], color='#ff7f0e', edgecolor='black', alpha=0.85, height=0.55)
    for idx, val in enumerate(pivot_diff['Căng thẳng - Cơ sở (%)']):
        ax2.text(val + 0.02, idx, f"+{val:.2f}%", va='center', fontsize=9, fontweight='bold', color='#b22222')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(entities, fontsize=9, fontweight='bold')
    ax2.set_xlabel("Độ tăng Nợ xấu khi xảy ra Cú sốc Căng thẳng (Điểm %)", fontsize=10, fontweight='bold')
    ax2.set_title("(B) Độ nhạy Căng thẳng Rủi ro Tín dụng (Stress Shock Delta)", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)

    plt.suptitle("HÌNH 15: KIỂM ĐỊNH SỨC CHỊU ĐỰNG RỦI RO NỢ XẤU (MACROECONOMIC STRESS TESTING) KÈM KTC 95%", 
                 fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" -> Đã lưu biểu đồ Stress Test tại: {save_path}")


def run_evaluation_pipeline():
    print("=" * 80)
    print("BẮT ĐẦU BƯỚC 08: ĐÁNH GIÁ TỔNG HỢP MÔ HÌNH & STRESS TESTING KỊCH BẢN VĨ MÔ")
    print("=" * 80)

    # 1. Đọc dữ liệu
    df_trans, df_clust, train, val, test = load_and_prepare_data()

    # 2. Bảng tổng hợp các chỉ số toán học
    print("\n--- NHIỆM VỤ 8.1: BẢNG TỔNG HỢP CHỈ SỐ TOÁN HỌC CHUẨN DA - SGU ---")
    metrics_df, ols_model, features_ols = compute_all_model_metrics(train, test)
    print(metrics_df[['Mô hình', 'R2 Test', 'MAE (%)', 'RMSE (%)', 'MAPE (%)']].to_string(index=False))

    # 3. Phương trình hồi quy và Standardized Betas
    print("\n--- NHIỆM VỤ 8.2: PHƯƠNG TRÌNH HỒI QUY & HỆ SỐ BETA CHUẨN HÓA ---")
    df_betas = calculate_standardized_betas(ols_model, train, features_ols)
    print("\nXếp hạng mức độ liên kết tương đối (Standardized Beta):")
    print(df_betas[['Coef_Raw', 'p_value', 'Std_Beta']].round(4).to_string())

    # 4. Dự báo 3 Kịch bản Stress Testing
    print("\n--- NHIỆM VỤ 8.3: DỰ BÁO KỊCH BẢN STRESS TESTING VĨ MÔ KÈM KTC 95% ---")
    df_scen_res = run_scenario_stress_testing(ols_model, df_clust)
    print(df_scen_res.to_string(index=False))

    # 5. Vẽ biểu đồ Fig 15
    fig_15_path = os.path.join(FIGURES_DIR, "fig_15_scenario_forecast_intervals.png")
    plot_fig_15_stress_test(df_scen_res, fig_15_path)

    # 6. Tự kiểm thử (Self-test)
    run_step_08_self_test(fig_15_path, metrics_df, df_scen_res)

    print("=" * 80)
    print("HOÀN TẤT BƯỚC 08: ĐÁNH GIÁ TỔNG HỢP VÀ DỰ BÁO KỊCH BẢN!")
    print("=" * 80)


def run_step_08_self_test(fig15, metrics_df, df_scen_res):
    """
    Kiểm thử tự động các kết quả của Bước 08.
    """
    print("\n--- CHẠY KIỂM THỬ TỰ ĐỘNG BƯỚC 08 (SELF-TEST) ---")
    assert os.path.exists(fig15), f"Thiếu file biểu đồ {fig15}"
    assert os.path.getsize(fig15) > 10000, f"File {fig15} dung lượng bất thường"
    assert not metrics_df.isna().any().any(), "Tồn tại NaN trong bảng đánh giá mô hình"
    assert not df_scen_res.isna().any().any(), "Tồn tại NaN trong kết quả kịch bản Stress Test"
    
    # Kiểm tra kịch bản Adverse Stress phải có nợ xấu cao hơn Baseline
    base_npl = df_scen_res.loc[(df_scen_res['Thực thể']=='Toàn ngành (Hệ thống)') & (df_scen_res['Kịch bản']=='Cơ sở (Baseline)'), 'Dự báo NPL (%)'].values[0]
    stress_npl = df_scen_res.loc[(df_scen_res['Thực thể']=='Toàn ngành (Hệ thống)') & (df_scen_res['Kịch bản']=='Căng thẳng (Adverse Stress)'), 'Dự báo NPL (%)'].values[0]
    assert stress_npl > base_npl, f"Kịch bản căng thẳng ({stress_npl}%) phải lớn hơn kịch bản cơ sở ({base_npl}%)"

    print(f" -> Kịch bản Cơ sở: NPL = {base_npl:.2f}% | Kịch bản Căng thẳng: NPL = {stress_npl:.2f}%")
    print("[V] TẤT CẢ 5/5 ĐIỀU KIỆN KIỂM THỬ BƯỚC 08 ĐỀU ĐẠT CHUẨN 100%!")


if __name__ == "__main__":
    run_evaluation_pipeline()
