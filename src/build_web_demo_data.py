"""
Sinh dữ liệu JSON đồng bộ (Zero-Hallucination) cho Trang Web Demo độc lập (demo/data.js)
từ bộ dữ liệu đã xử lý trong data/processed/ và mô hình OLS No-NVB thực nghiệm.
"""

import json
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
DEMO_DIR = os.path.join(BASE_DIR, "demo")
os.makedirs(DEMO_DIR, exist_ok=True)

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

FEATURES_OLS = [
    "NPL", "ROA", "CAR", "LDR", "CIR", "SIZE", "Credit_Growth",
    "GDP", "CPI", "TUI", "Macro_Regime_COVID", "Macro_Regime_Post_COVID"
]


def eval_models(models_dict, y_true, mask=None):
    y_eval = y_true[mask] if mask is not None else y_true
    y_bar = np.mean(y_eval)
    tss = np.sum((y_eval - y_bar) ** 2)
    rows = []
    for name, pred in models_dict.items():
        p_eval = pred[mask] if mask is not None else pred
        ess = np.sum((y_eval - p_eval) ** 2)
        r2 = float(1.0 - ess / tss)
        mae = float(mean_absolute_error(y_eval, p_eval) * 100.0)
        rmse = float(root_mean_squared_error(y_eval, p_eval) * 100.0)
        mape = float(np.mean(np.abs((y_eval - p_eval) / y_eval)) * 100.0)
        rows.append({
            "model": name,
            "r2": round(r2, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
        })
    rows.sort(key=lambda x: x["r2"], reverse=True)
    return rows


def main():
    df_clean = pd.read_csv(os.path.join(DATA_PROCESSED, "clean_data.csv"))
    df_clust = pd.read_csv(os.path.join(DATA_PROCESSED, "vn_banks_clustered_results.csv"))
    df_trans = pd.read_csv(os.path.join(DATA_PROCESSED, "vn_banks_transformed_unscaled.csv"))
    df_test_pred = pd.read_csv(os.path.join(DATA_PROCESSED, "vn_banks_test_predictions.csv"))

    # 1. Huấn luyện mô hình OLS No-NVB (26 NH lành mạnh) + HC3 để trích xuất hệ số & ma trận hiệp phương sai chính xác
    train = df_trans[df_trans["Split_Set"] == "Train"].copy()
    test = df_trans[df_trans["Split_Set"] == "Test"].copy()
    train_no_nvb = train[train["Bank"] != "NVB"].copy()

    X_train_no_nvb = sm.add_constant(train_no_nvb[FEATURES_OLS], has_constant="add")
    y_train_no_nvb = train_no_nvb["Target_NPL_next"]
    ols_no_nvb = sm.OLS(y_train_no_nvb, X_train_no_nvb).fit()
    ols_no_nvb_hc3 = sm.OLS(y_train_no_nvb, X_train_no_nvb).fit(cov_type="HC3")

    param_order = ["const"] + FEATURES_OLS
    params = [float(ols_no_nvb.params[k]) for k in param_order]
    cov_matrix = ols_no_nvb.cov_params().loc[param_order, param_order].values.tolist()
    df_resid = int(ols_no_nvb.df_resid)
    t_crit_95 = float(stats.t.ppf(0.975, df_resid))

    # Standardized betas + HC3 inference table
    s_y = float(y_train_no_nvb.std())
    hc3_table = []
    for feat in FEATURES_OLS:
        s_x = float(train_no_nvb[feat].std())
        coef = float(ols_no_nvb_hc3.params[feat])
        hc3_table.append({
            "feature": feat,
            "coef": round(coef, 6),
            "se_hc3": round(float(ols_no_nvb_hc3.bse[feat]), 6),
            "t_hc3": round(float(ols_no_nvb_hc3.tvalues[feat]), 3),
            "p_hc3": round(float(ols_no_nvb_hc3.pvalues[feat]), 5),
            "std_beta": round(coef * (s_x / s_y), 4),
            "significant": bool(ols_no_nvb_hc3.pvalues[feat] < 0.05),
        })
    hc3_table.sort(key=lambda x: abs(x["std_beta"]), reverse=True)

    # 2. Đánh giá 9 mô hình trên tập Test (81 obs và 78 obs No-NVB) khớp step_08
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
    metrics_81 = eval_models(models_dict, y_test, mask=None)
    metrics_78 = eval_models(models_dict, y_test, mask=mask_no_nvb)

    # 3. Dữ liệu chuỗi thời gian theo từng ngân hàng (756 dòng)
    series_by_bank = {}
    for bank, grp in df_clean.sort_values(["Bank", "Time"]).groupby("Bank"):
        recs = []
        for _, r in grp.iterrows():
            recs.append({
                "t": r["Time"],
                "regime": r["Macro_Regime"],
                "npl": round(float(r["NPL"] * 100.0), 3),
                "roa": round(float(r["ROA"] * 100.0), 3),
                "roe": round(float(r["ROE"] * 100.0), 3),
                "car": round(float(r["CAR"] * 100.0), 3),
                "ldr": round(float(r["LDR"] * 100.0), 3),
                "cir": round(float(r["CIR"] * 100.0), 3),
                "size": round(float(r["SIZE"]), 4),
                "size_abs": round(float(r["Size_Abs"]), 1),
                "cg": None if pd.isna(r["Credit_Growth"]) else round(float(r["Credit_Growth"] * 100.0), 3),
                "gdp": round(float(r["GDP"] * 100.0), 3),
                "cpi": round(float(r["CPI"]), 2),
                "tui": round(float(r["TUI"]), 1),
            })
        series_by_bank[bank] = recs

    # Trung bình ngành theo quý (26 NH lành mạnh & toàn bộ 27 NH)
    industry_quarters = []
    for t_val, grp in df_clean.groupby("Time"):
        grp26 = grp[grp["Bank"] != "NVB"]
        industry_quarters.append({
            "t": t_val,
            "regime": grp["Macro_Regime"].iloc[0],
            "npl_27": round(float(grp["NPL"].mean() * 100.0), 3),
            "npl_26": round(float(grp26["NPL"].mean() * 100.0), 3),
            "roa_26": round(float(grp26["ROA"].mean() * 100.0), 3),
            "roe_26": round(float(grp26["ROE"].mean() * 100.0), 3),
            "gdp": round(float(grp["GDP"].iloc[0] * 100.0), 2),
            "cpi": round(float(grp["CPI"].iloc[0]), 2),
            "tui": round(float(grp["TUI"].iloc[0]), 1),
        })
    industry_quarters.sort(key=lambda x: x["t"])

    # 4. Hồ sơ 27 ngân hàng + PCA + Phân cụm
    # Trung vị ngành tính trên 26 NH lành mạnh (loại NVB) để khớp 100% với app.py & nhãn Radar
    ind_median = (
        df_clean[df_clean["Bank"] != "NVB"]
        .groupby("Bank")[["ROA", "ROE", "CAR", "LDR", "CIR", "NPL"]]
        .mean()
        .median()
    )
    industry_median = {
        "roa": round(float(ind_median["ROA"] * 100.0), 3),
        "roe": round(float(ind_median["ROE"] * 100.0), 3),
        "car": round(float(ind_median["CAR"] * 100.0), 3),
        "ldr": round(float(ind_median["LDR"] * 100.0), 3),
        "cir": round(float(ind_median["CIR"] * 100.0), 3),
        "npl": round(float(ind_median["NPL"] * 100.0), 3),
    }

    banks_profile = []
    for _, r in df_clust.sort_values("Bank").iterrows():
        code = r["Bank"]
        banks_profile.append({
            "code": code,
            "name": BANK_NAMES.get(code, code),
            "cluster_k4": int(r["Cluster_K4"]),
            "cluster_name": r["Cluster_Name_K4"],
            "cluster_dbscan": int(r["Cluster_DBSCAN"]),
            "size": round(float(r["SIZE"]), 4),
            "size_abs": round(float(r["Size_Abs"]), 1),
            "roa": round(float(r["ROA"] * 100.0), 3),
            "roe": round(float(r["ROE"] * 100.0), 3),
            "car": round(float(r["CAR"] * 100.0), 3),
            "ldr": round(float(r["LDR"] * 100.0), 3),
            "cir": round(float(r["CIR"] * 100.0), 3),
            "npl": round(float(r["NPL"] * 100.0), 3),
            "rho": round(float(r["rho_NPL"]), 4),
            "pc1": round(float(r["PC1"]), 4),
            "pc2": round(float(r["PC2"]), 4),
        })

    # Tóm tắt 4 cụm + điểm trung bình dùng cho Stress Testing theo cụm
    cluster_order = [0, 2, 1, 3]
    cluster_profiles = []
    for cid in cluster_order:
        sub = df_clust[df_clust["Cluster_K4"] == cid]
        cluster_profiles.append({
            "id": cid,
            "name": sub["Cluster_Name_K4"].iloc[0],
            "count": int(len(sub)),
            "banks": sorted(sub["Bank"].tolist()),
            "size": round(float(sub["SIZE"].mean()), 4),
            "size_abs": round(float(sub["Size_Abs"].mean()), 1),
            "roa": round(float(sub["ROA"].mean() * 100.0), 4),
            "roe": round(float(sub["ROE"].mean() * 100.0), 4),
            "car": round(float(sub["CAR"].mean() * 100.0), 4),
            "ldr": round(float(sub["LDR"].mean() * 100.0), 4),
            "cir": round(float(sub["CIR"].mean() * 100.0), 4),
            "npl": round(float(sub["NPL"].mean() * 100.0), 4),
            "rho": round(float(sub["rho_NPL"].mean()), 4),
        })

    # Điểm trung bình 26 NH lành mạnh cho Stress Testing toàn ngành
    c26 = df_clust[df_clust["Bank"] != "NVB"].mean(numeric_only=True)
    healthy26_avg = {
        "npl": round(float(c26["NPL"] * 100.0), 4),
        "roa": round(float(c26["ROA"] * 100.0), 4),
        "car": round(float(c26["CAR"] * 100.0), 4),
        "ldr": round(float(c26["LDR"] * 100.0), 4),
        "cir": round(float(c26["CIR"] * 100.0), 4),
        "size": round(float(c26["SIZE"]), 4),
    }

    # 5. Dữ liệu tập Test (81 dòng)
    test_rows = []
    for _, r in df_test_pred.sort_values(["Time", "Bank"]).iterrows():
        test_rows.append({
            "bank": r["Bank"],
            "time": r["Time"],
            "actual": round(float(r["Target_NPL_next"] * 100.0), 3),
            "npl_t": round(float(r["NPL"] * 100.0), 3),
            "pred_ols_nonvb": round(float(r["Pred_OLS_NoNVB"] * 100.0), 3),
            "err_ols_nonvb": round(float(r["Error_OLS_NoNVB"] * 100.0), 3),
            "pred_ar1_nonvb": round(float(r["Pred_Panel_AR1_NoNVB"] * 100.0), 3),
            "err_ar1_nonvb": round(float(r["Error_Panel_AR1_NoNVB"] * 100.0), 3),
            "pred_ols_all": round(float(r["Pred_OLS"] * 100.0), 3),
            "err_ols_all": round(float(r["Error_OLS"] * 100.0), 3),
        })

    payload = {
        "meta": {
            "total_banks": 27,
            "total_quarters": 28,
            "clean_obs": int(len(df_clean)),
            "train_obs": int(len(train)),
            "val_obs": int((df_trans["Split_Set"] == "Val").sum()),
            "test_obs": int(len(test)),
            "pca_var_pc1": 50.98,
            "pca_var_pc2": 18.51,
            "pca_var_total": 69.49,
            "silhouette_k4": 0.2793,
            "sbv_threshold": 3.0,
        },
        "industry_median": industry_median,
        "healthy26_avg": healthy26_avg,
        "industry_quarters": industry_quarters,
        "banks": banks_profile,
        "clusters": cluster_profiles,
        "series": series_by_bank,
        "ols_model": {
            "param_order": param_order,
            "params": params,
            "cov_matrix": cov_matrix,
            "df_resid": df_resid,
            "t_crit_95": t_crit_95,
            "r2_train": round(float(ols_no_nvb.rsquared), 4),
            "adj_r2_train": round(float(ols_no_nvb.rsquared_adj), 4),
            "rho_npl": round(float(ols_no_nvb.params["NPL"]), 4),
            "hc3_table": hc3_table,
        },
        "model_metrics": {
            "all_81": metrics_81,
            "healthy_78": metrics_78,
        },
        "test_predictions": test_rows,
    }

    out_path = os.path.join(DEMO_DIR, "data.js")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated from data/processed/* & statsmodels OLS No-NVB (Zero Hallucination)\n")
        f.write("window.BANKING_DEMO_DATA = ")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")

    print(f"[OK] Exported {out_path} ({os.path.getsize(out_path):,} bytes)")
    print(f"     OLS No-NVB R2 Train={payload['ols_model']['r2_train']}, rho={payload['ols_model']['rho_npl']}, t_crit={t_crit_95:.4f}")


if __name__ == "__main__":
    main()
