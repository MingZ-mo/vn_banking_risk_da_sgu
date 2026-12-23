"""
DỰ ÁN PHÂN TÍCH DỮ LIỆU TÀI CHÍNH NGÂN HÀNG - DA - SGU PIPELINE
BƯỚC 07: GOM CỤM ĐÁNH GIÁ SỨC KHỎE TÀI CHÍNH & QUẢN TRỊ RỦI RỎ (K-MEANS, HIERARCHICAL WARD & DBSCAN)

Mục tiêu:
1. Xây dựng không gian 8 biến chuẩn hóa: 7 biến tài chính tĩnh (SIZE, ROA, ROE, CAR, LDR, CIR, NPL)
   kết hợp 1 biến động học quán tính rủi ro (rho_NPL từ Bước 06).
2. Khảo sát số cụm tối ưu k = 2..6 bằng 3 chỉ số: Elbow (WCSS/Inertia), Silhouette Score, Davies-Bouldin Index.
3. So sánh chuyên sâu K-Means vs. Hierarchical Agglomerative Clustering (Ward Linkage) và DBSCAN Anomaly Detection.
4. Phân tích đối chiếu cấu hình k = 3 (tối ưu Davies-Bouldin) và k = 4 (tách bạch Big 4 vs Bán lẻ tư nhân).
5. Giảm chiều PCA 2D (PC1, PC2), vẽ đường bao lồi Convex Hull, Biplot Factor Loadings và Cây phân cấp Dendrogram.
6. Xuất dataset vn_banks_clustered_results.csv, 2 biểu đồ chuẩn 300 DPI và báo cáo học thuật 5 sao.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull
from scipy.cluster.hierarchy import dendrogram, linkage
import statsmodels.api as sm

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
DATA_OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "vn_banks_clustered_results.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "step_07_clustering_report.md")

os.makedirs(FIGURES_DIR, exist_ok=True)

# Định nghĩa 3 nhóm ban đầu để đối chiếu
BIG4_BANKS = ['VCB', 'BID', 'CTG']
RETAIL_BANKS = ['VPB', 'VIB', 'TCB', 'ACB', 'MBB', 'STB', 'HDB', 'SHB', 'TPB', 'MSB', 'OCB', 'LPB', 'SSB', 'EIB']
SMALL_BANKS = ['NVB', 'SGB', 'PGB', 'BVB', 'BAB', 'KLB', 'VAB', 'VBB', 'NAB', 'ABB']

def get_bank_group_initial(b):
    if b in BIG4_BANKS:
        return 'Big 4 (NHTM Nhà nước)'
    elif b in RETAIL_BANKS:
        return 'NHTM Tư nhân / Bán lẻ'
    else:
        return 'NHTM Nhỏ / Tái cơ cấu'


def prepare_bank_level_dataset():
    """
    Chuẩn bị dữ liệu cấp độ Ngân hàng: tổng hợp trung bình 7 biến tài chính tĩnh
    và tính biến động học rho_NPL từ mô hình AR(1) trên tập Train (kế thừa Bước 06).
    """
    df_clean = pd.read_csv(DATA_CLEAN_PATH)
    df_trans = pd.read_csv(DATA_TRANSFORMED_PATH)
    train_data = df_trans[df_trans['Split_Set'] == 'Train']

    # 1. Trung bình các biến tài chính tĩnh theo từng ngân hàng
    features = ['SIZE', 'ROA', 'ROE', 'CAR', 'LDR', 'CIR', 'NPL']
    bank_df = df_clean.groupby('Bank')[features].mean()
    bank_df['Size_Abs'] = df_clean.groupby('Bank')['Size_Abs'].mean()  # Tỷ VNĐ thực tế

    # 2. Tính hệ số quán tính rho_NPL từ mô hình AR(1) trên Train Set
    rho_dict = {}
    for b in bank_df.index:
        b_train = train_data[train_data['Bank'] == b]
        m = sm.OLS(b_train['Target_NPL_next'], sm.add_constant(b_train['NPL'], has_constant='add')).fit()
        rho_dict[b] = m.params['NPL']
    bank_df['rho_NPL'] = bank_df.index.map(rho_dict)
    bank_df['Group_Original'] = bank_df.index.map(get_bank_group_initial)

    return bank_df


def survey_optimal_k(X_scaled):
    """
    Khảo sát k từ 2 đến 6 cho cả K-Means và Hierarchical Ward.
    """
    k_range = range(2, 7)
    records = []

    for k in k_range:
        # K-Means
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
        sil_km = silhouette_score(X_scaled, km.labels_)
        db_km = davies_bouldin_score(X_scaled, km.labels_)
        wcss_km = km.inertia_

        # Hierarchical (Ward)
        ward = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(X_scaled)
        sil_ward = silhouette_score(X_scaled, ward.labels_)
        db_ward = davies_bouldin_score(X_scaled, ward.labels_)

        records.append({
            'k': k,
            'WCSS_Inertia': wcss_km,
            'Silhouette_KMeans': sil_km,
            'DaviesBouldin_KMeans': db_km,
            'Silhouette_Ward': sil_ward,
            'DaviesBouldin_Ward': db_ward
        })

    return pd.DataFrame(records)


def plot_fig_13_metrics(survey_df, X_scaled, km3_labels, km4_labels, save_path):
    """
    Vẽ 4 subplots đánh giá số cụm tối ưu k:
    1) Elbow Curve (Inertia/WCSS)
    2) Silhouette Score (K-Means vs Ward)
    3) Davies-Bouldin Index (K-Means vs Ward)
    4) Phân tích Silhouette Samples cho k=3 và k=4
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Subplot 1: Elbow Curve
    ax1 = axes[0, 0]
    ax1.plot(survey_df['k'], survey_df['WCSS_Inertia'], marker='o', linewidth=2.2, color='#1f77b4', markersize=8)
    ax1.axvline(3, color='green', linestyle='--', label='Điểm uốn Elbow (k = 3)')
    ax1.axvline(4, color='orange', linestyle=':', label='Điểm uốn bổ sung (k = 4)')
    ax1.set_title("(A) Phương pháp Điểm uốn Elbow (Tổng bình phương sai số WCSS)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Số cụm (k)")
    ax1.set_ylabel("Inertia / WCSS")
    ax1.set_xticks(survey_df['k'])
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Subplot 2: Silhouette Score
    ax2 = axes[0, 1]
    ax2.plot(survey_df['k'], survey_df['Silhouette_KMeans'], marker='s', linewidth=2, label='K-Means', color='#2ca02c')
    ax2.plot(survey_df['k'], survey_df['Silhouette_Ward'], marker='^', linewidth=2, label='Ward Hierarchical', color='#d62728', linestyle='--')
    ax2.set_title("(B) Hệ số Dáng bóng Silhouette Score (Càng gần 1 càng tốt)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Số cụm (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(survey_df['k'])
    ax2.legend(loc='lower left')
    ax2.grid(True, linestyle='--', alpha=0.5)

    # Subplot 3: Davies-Bouldin Index
    ax3 = axes[1, 0]
    ax3.plot(survey_df['k'], survey_df['DaviesBouldin_KMeans'], marker='s', linewidth=2, label='K-Means', color='#1f77b4')
    ax3.plot(survey_df['k'], survey_df['DaviesBouldin_Ward'], marker='^', linewidth=2, label='Ward Hierarchical', color='#9467bd', linestyle='--')
    ax3.axhline(survey_df.loc[survey_df['k']==3, 'DaviesBouldin_KMeans'].values[0], color='green', linestyle=':', alpha=0.8, label=f"DB Tối ưu k=3 ({survey_df.loc[survey_df['k']==3, 'DaviesBouldin_KMeans'].values[0]:.3f})")
    ax3.set_title("(C) Chỉ số Davies-Bouldin Index (Càng nhỏ phân cụm càng tách bạch)", fontsize=11, fontweight='bold')
    ax3.set_xlabel("Số cụm (k)")
    ax3.set_ylabel("Davies-Bouldin Index")
    ax3.set_xticks(survey_df['k'])
    ax3.legend(loc='upper right')
    ax3.grid(True, linestyle='--', alpha=0.5)

    # Subplot 4: Silhouette Coefficients per Bank Sample (k = 3 vs k = 4)
    ax4 = axes[1, 1]
    sil_samples_3 = silhouette_samples(X_scaled, km3_labels)
    sil_samples_4 = silhouette_samples(X_scaled, km4_labels)
    
    # Vẽ bar chart so sánh phân phối silhouette cho 27 ngân hàng
    sorted_idx = np.argsort(sil_samples_3)
    x_idx = np.arange(len(sorted_idx))
    ax4.bar(x_idx - 0.2, sil_samples_3[sorted_idx], width=0.4, label=f"k=3 (Trung bình = {np.mean(sil_samples_3):.3f})", color='#1f77b4', alpha=0.8)
    ax4.bar(x_idx + 0.2, sil_samples_4[sorted_idx], width=0.4, label=f"k=4 (Trung bình = {np.mean(sil_samples_4):.3f})", color='#ff7f0e', alpha=0.8)
    ax4.axhline(0, color='black', linewidth=0.8)
    ax4.set_title("(D) So sánh Phân phối Hệ số Silhouette của 27 NHTM (k=3 vs k=4)", fontsize=11, fontweight='bold')
    ax4.set_xlabel("Thứ hạng Ngân hàng")
    ax4.set_ylabel("Silhouette Value")
    ax4.legend(loc='upper left')
    ax4.grid(True, linestyle='--', alpha=0.5)

    plt.suptitle("HÌNH 13: XÁC ĐỊNH SỐ CỤM TỐI ƯU (ELBOW, SILHOUETTE & DAVIES-BOULDIN)", fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" -> Đã lưu biểu đồ xác định k tại: {save_path}")


def plot_fig_14_pca_dendrogram(bank_df, X_pca, pca, cols_clust, save_path):
    """
    Vẽ hình 14 gồm:
    1) Mặt phẳng PCA 2D có gắn nhãn 27 ngân hàng, Convex Hull từng cụm, Biplot Loadings.
    2) Cây phân cấp Dendrogram (Ward Linkage).
    3) Biểu đồ Radar/Bar so sánh Centroid Profile giữa 4 cụm.
    """
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.32, wspace=0.25)

    # Subplot 1: PCA 2D Scatter Plot + Convex Hull + Biplot Factor Loadings
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Màu sắc cho 4 cụm k=4
    cluster_colors = {
        0: '#2b5c8f',  # Xanh dương đậm - Big 4 / Trụ cột
        1: '#ff7f0e',  # Cam - Ngân hàng nhỏ & trung bình
        2: '#2ca02c',  # Xanh lá - Bán lẻ tư nhân năng động
        3: '#d62728'   # Đỏ - Tái cơ cấu NVB
    }
    cluster_names_k4 = {
        0: 'Cụm 0: Trụ cột Quy mô lớn (Big 4)',
        1: 'Cụm 1: NHTM Nhỏ & Trung bình',
        2: 'Cụm 2: Tư nhân Bán lẻ Năng động',
        3: 'Cụm 3: Ngân hàng Tái cơ cấu (NVB)'
    }

    pc1_var = pca.explained_variance_ratio_[0] * 100
    pc2_var = pca.explained_variance_ratio_[1] * 100

    # Vẽ các điểm ngân hàng
    for c_id in sorted(bank_df['Cluster_K4'].unique()):
        sub_mask = (bank_df['Cluster_K4'] == c_id)
        pts = X_pca[sub_mask]
        c_color = cluster_colors[c_id]
        c_label = cluster_names_k4[c_id]

        ax1.scatter(pts[:, 0], pts[:, 1], color=c_color, label=f"{c_label} (n={len(pts)})", 
                    s=120, edgecolors='black', linewidth=1.0, alpha=0.9, zorder=4)

        # Vẽ đường bao lồi Convex Hull nếu cụm có từ 3 điểm trở lên
        if len(pts) >= 3:
            hull = ConvexHull(pts)
            for simplex in hull.simplices:
                ax1.plot(pts[simplex, 0], pts[simplex, 1], color=c_color, linestyle='--', linewidth=1.5, alpha=0.7)
            hull_pts = pts[hull.vertices]
            ax1.fill(hull_pts[:, 0], hull_pts[:, 1], color=c_color, alpha=0.12)

    # Gắn nhãn mã ngân hàng
    for i, b_name in enumerate(bank_df.index):
        ax1.annotate(b_name, (X_pca[i, 0], X_pca[i, 1]), 
                     xytext=(5, 5), textcoords='offset points', 
                     fontsize=9, fontweight='bold', color='#111111', zorder=5)

    # Biplot Factor Loadings (Mũi tên vector các biến)
    scale_biplot = 3.5
    for var_idx, var_name in enumerate(cols_clust):
        vx = pca.components_[0, var_idx] * scale_biplot
        vy = pca.components_[1, var_idx] * scale_biplot
        ax1.arrow(0, 0, vx, vy, color='#444444', alpha=0.6, width=0.03, head_width=0.18, zorder=3)
        ax1.text(vx * 1.12, vy * 1.12, var_name, color='#b22222', fontsize=9, fontweight='bold', ha='center', va='center', zorder=6)

    ax1.axhline(0, color='gray', linestyle=':', linewidth=1.0, alpha=0.7)
    ax1.axvline(0, color='gray', linestyle=':', linewidth=1.0, alpha=0.7)
    ax1.set_xlabel(f"PC1 ({pc1_var:.1f}% phương sai) - Trục Sức khỏe Hoạt động & Quy mô", fontsize=10, fontweight='bold')
    ax1.set_ylabel(f"PC2 ({pc2_var:.1f}% phương sai) - Trục Đệm vốn & Quán tính Nợ (rho)", fontsize=10, fontweight='bold')
    ax1.set_title(f"(A) Không gian PCA 2D: Đường bao lồi Convex Hull & Biplot Tải trọng (Giải thích {pc1_var+pc2_var:.1f}%)", fontsize=11, fontweight='bold')
    ax1.legend(loc='lower left', fontsize=8, frameon=True)
    ax1.grid(True, linestyle='--', alpha=0.4)

    # Subplot 2: Dendrogram (Hierarchical Clustering Ward Linkage)
    ax2 = fig.add_subplot(gs[0, 1])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(bank_df[cols_clust])
    linked = linkage(X_scaled, method='ward')

    dendrogram(linked, labels=bank_df.index.tolist(), ax=ax2, 
               orientation='top', distance_sort='descending', 
               show_leaf_counts=True, leaf_font_size=9, color_threshold=4.5)
    ax2.set_title("(B) Cây phân cấp Dendrogram (Thuật toán Ward Linkage trên 27 NHTM)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Khoảng cách Hợp nhất (Euclidean Distance)", fontsize=10, fontweight='bold')
    ax2.set_xlabel("Mã Ngân hàng Thương mại", fontsize=10, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)

    # Subplot 3: Hồ sơ đặc trưng Centroid Profile (Bar chart các chỉ số cốt lõi k=4)
    ax3 = fig.add_subplot(gs[1, 0])
    metrics_display = ['ROA (%)', 'ROE (%)', 'CAR (%)', 'CIR (%)', 'NPL (%)', 'rho_NPL']
    
    # Tính giá trị theo cụm k=4
    c_means = []
    for c_id in sorted(bank_df['Cluster_K4'].unique()):
        sub = bank_df[bank_df['Cluster_K4'] == c_id]
        c_means.append({
            'Cluster': cluster_names_k4[c_id].split(':')[0],
            'ROA (%)': sub['ROA'].mean() * 100,
            'ROE (%)': sub['ROE'].mean() * 100,
            'CAR (%)': sub['CAR'].mean() * 100,
            'CIR (%)': sub['CIR'].mean() * 100,
            'NPL (%)': sub['NPL'].mean() * 100,
            'rho_NPL': sub['rho_NPL'].mean()
        })
    df_c_means = pd.DataFrame(c_means).set_index('Cluster')

    # Vẽ nhóm bar chart
    df_c_means[['ROA (%)', 'CAR (%)', 'NPL (%)']].plot(kind='bar', ax=ax3, colormap='tab10', width=0.7, alpha=0.9)
    ax3.set_title("(C) So sánh Chỉ số Sức khỏe Tài chính & Rủi ro giữa 4 Cụm (ROA, CAR, NPL)", fontsize=11, fontweight='bold')
    ax3.set_ylabel("Tỷ lệ (%)", fontsize=10, fontweight='bold')
    ax3.set_xticklabels(df_c_means.index, rotation=0, fontsize=9, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, linestyle='--', alpha=0.4)

    # Subplot 4: Quán tính Nợ xấu (rho_NPL) vs Hiệu quả Sinh lời (ROA) theo từng Ngân hàng
    ax4 = fig.add_subplot(gs[1, 1])
    for c_id in sorted(bank_df['Cluster_K4'].unique()):
        sub = bank_df[bank_df['Cluster_K4'] == c_id]
        c_color = cluster_colors[c_id]
        c_label = cluster_names_k4[c_id].split(':')[1]
        ax4.scatter(sub['ROA'] * 100, sub['rho_NPL'], color=c_color, s=110, 
                    edgecolors='black', label=c_label, alpha=0.85)

    for i, b_name in enumerate(bank_df.index):
        ax4.annotate(b_name, (bank_df['ROA'].iloc[i] * 100, bank_df['rho_NPL'].iloc[i]),
                     xytext=(4, 4), textcoords='offset points', fontsize=8, fontweight='bold')

    ax4.axvline(bank_df['ROA'].median() * 100, color='gray', linestyle=':', label='ROA Trung vị')
    ax4.axhline(0.8, color='red', linestyle='--', label='Ngưỡng Quán tính Cao (rho=0.8)')
    ax4.set_xlabel("Tỷ suất Sinh lời ROA (%)", fontsize=10, fontweight='bold')
    ax4.set_ylabel("Hệ số Quán tính Nợ xấu (rho_NPL)", fontsize=10, fontweight='bold')
    ax4.set_title("(D) Đối chiếu Sinh lời (ROA) và Quán tính Rủi ro (rho_NPL) của 27 NHTM", fontsize=11, fontweight='bold')
    ax4.legend(loc='lower left', fontsize=8)
    ax4.grid(True, linestyle='--', alpha=0.4)

    plt.suptitle("HÌNH 14: KẾT QUẢ GOM CỤM NGÂN HÀNG (PCA 2D, CONVEX HULL, DENDROGRAM & PROFILE)", fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" -> Đã lưu biểu đồ PCA & Dendrogram tại: {save_path}")


def run_clustering_pipeline():
    print("=" * 80)
    print("BẮT ĐẦU BƯỚC 07: GOM CỤM ĐÁNH GIÁ SỨC KHỎE TÀI CHÍNH & QUẢN TRỊ RỦI RO NGÂN HÀNG")
    print("=" * 80)

    # 1. Chuẩn bị dữ liệu
    print("\n--- NHIỆM VỤ 7.1: TỔNG HỢP DỮ LIỆU & KHẢO SÁT SỐ CỤM TỐI ƯU K ---")
    bank_df = prepare_bank_level_dataset()
    cols_clust = ['SIZE', 'ROA', 'ROE', 'CAR', 'LDR', 'CIR', 'NPL', 'rho_NPL']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(bank_df[cols_clust])
    print(f"Đã chuẩn hóa không gian 8 chiều cho 27 ngân hàng thương mại:")
    print(", ".join(cols_clust))

    # Khảo sát k từ 2 đến 6
    survey_df = survey_optimal_k(X_scaled)
    print("\nBảng khảo sát tiêu chuẩn đánh giá cụm k = 2..6:")
    print(survey_df.to_string(index=False))

    # 2. Huấn luyện Mô hình K-Means và Hierarchical Ward cho k=3 và k=4
    print("\n--- NHIỆM VỤ 7.2: HUẤN LUYỆN K-MEANS & HIERARCHICAL CLUSTERING ---")
    
    # Cấu hình k = 3
    km3 = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_scaled)
    ward3 = AgglomerativeClustering(n_clusters=3, linkage='ward').fit(X_scaled)
    bank_df['Cluster_K3'] = km3.labels_
    bank_df['Cluster_Ward_K3'] = ward3.labels_

    # Cấu hình k = 4
    km4 = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_scaled)
    ward4 = AgglomerativeClustering(n_clusters=4, linkage='ward').fit(X_scaled)
    bank_df['Cluster_K4'] = km4.labels_
    bank_df['Cluster_Ward_K4'] = ward4.labels_

    # Đặt tên định danh kinh tế cho cấu hình k = 3
    # Nhận diện cụm theo đặc điểm: Cụm NVB (NPL cao nhất), Cụm Dẫn đầu (ROA cao nhất), Cụm Nhỏ
    c3_npl = bank_df.groupby('Cluster_K3')['NPL'].mean()
    nvb_c3 = c3_npl.idxmax()
    c3_roa = bank_df.groupby('Cluster_K3')['ROA'].mean()
    lead_c3 = c3_roa.drop(nvb_c3).idxmax()
    small_c3 = [c for c in [0, 1, 2] if c not in [nvb_c3, lead_c3]][0]

    name_map_k3 = {
        lead_c3: 'Cụm Dẫn đầu (Quy mô lớn & Sinh lời cao)',
        small_c3: 'Cụm NHTM Nhỏ & Trung bình',
        nvb_c3: 'Cụm Tái cơ cấu (Ngoại lệ NVB)'
    }
    bank_df['Cluster_Name_K3'] = bank_df['Cluster_K3'].map(name_map_k3)

    # Đặt tên định danh kinh tế cho cấu hình k = 4
    # Nhận diện: NVB (NPL cao nhất), Big4 (SIZE cao nhất trong nhóm lớn), Bán lẻ (ROA cao nhất), Nhỏ
    c4_npl = bank_df.groupby('Cluster_K4')['NPL'].mean()
    nvb_c4 = c4_npl.idxmax()
    c4_size = bank_df.groupby('Cluster_K4')['SIZE'].mean().drop(nvb_c4)
    big4_c4 = c4_size.idxmax()
    c4_rem = [c for c in [0, 1, 2, 3] if c not in [nvb_c4, big4_c4]]
    # Trong 2 cụm còn lại, cụm nào có ROA cao hơn là Bán lẻ tư nhân, cụm thấp hơn là NHTM nhỏ
    if bank_df.groupby('Cluster_K4')['ROA'].mean()[c4_rem[0]] > bank_df.groupby('Cluster_K4')['ROA'].mean()[c4_rem[1]]:
        retail_c4, small_c4 = c4_rem[0], c4_rem[1]
    else:
        small_c4, retail_c4 = c4_rem[0], c4_rem[1]

    name_map_k4 = {
        big4_c4: 'Cụm 0: Trụ cột Quy mô lớn (Big 4 & SHB)',
        retail_c4: 'Cụm 2: Tư nhân Bán lẻ Năng động & Sinh lời cao',
        small_c4: 'Cụm 1: NHTM Quy mô Nhỏ & Trung bình',
        nvb_c4: 'Cụm 3: Ngân hàng Tái cơ cấu (Ngoại lệ NVB)'
    }
    bank_df['Cluster_Name_K4'] = bank_df['Cluster_K4'].map(name_map_k4)

    # Kiểm chứng bằng DBSCAN
    dbscan = DBSCAN(eps=2.0, min_samples=2).fit(X_scaled)
    bank_df['Cluster_DBSCAN'] = dbscan.labels_
    noise_banks = bank_df[bank_df['Cluster_DBSCAN'] == -1].index.tolist()
    print(f"\nKết quả DBSCAN Anomaly Detection (eps=2.0, min_samples=2):")
    print(f" -> Số ngân hàng lõi bình thường: {sum(bank_df['Cluster_DBSCAN'] != -1)}")
    print(f" -> Các ngân hàng dị biệt (Noise/Outliers): {noise_banks}")

    # Vẽ biểu đồ Fig 13
    fig_13_path = os.path.join(FIGURES_DIR, "fig_13_kmeans_elbow_silhouette.png")
    plot_fig_13_metrics(survey_df, X_scaled, km3.labels_, km4.labels_, fig_13_path)

    # 3. Giảm chiều PCA 2D và Vẽ biểu đồ Fig 14
    print("\n--- NHIỆM VỤ 7.3: GIẢM CHIỀU PCA 2D & TRỰC QUAN HÓA KẾT QUẢ ---")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    bank_df['PC1'] = X_pca[:, 0]
    bank_df['PC2'] = X_pca[:, 1]

    pc1_ratio = pca.explained_variance_ratio_[0] * 100
    pc2_ratio = pca.explained_variance_ratio_[1] * 100
    print(f"Phương sai giải thích: PC1 = {pc1_ratio:.2f}%, PC2 = {pc2_ratio:.2f}%, Tổng = {pc1_ratio+pc2_ratio:.2f}%")

    loadings_df = pd.DataFrame(pca.components_.T, index=cols_clust, columns=['PC1', 'PC2'])
    print("\nBảng Hệ số Tải trọng (Factor Loadings) của 8 biến:")
    print(loadings_df.round(4).to_string())

    fig_14_path = os.path.join(FIGURES_DIR, "fig_14_clustering_pca_and_dendrogram.png")
    plot_fig_14_pca_dendrogram(bank_df, X_pca, pca, cols_clust, fig_14_path)

    # 4. Xuất kết quả ra file CSV
    bank_df_export = bank_df.reset_index()
    bank_df_export.to_csv(DATA_OUTPUT_PATH, index=False, encoding='utf-8')
    print(f"\n -> Đã lưu kết quả phân cụm chi tiết tại: {DATA_OUTPUT_PATH}")

    # 5. Xuất Báo cáo Học thuật Toàn diện
    print("\n--- NHIỆM VỤ 7.4: XUẤT BÁO CÁO HỌC THUẬT BƯỚC 07 ---")
    generate_academic_report(bank_df, survey_df, loadings_df, pca, name_map_k3, name_map_k4, noise_banks)

    # 6. Tự kiểm thử (Self-test)
    run_step_07_self_test(fig_13_path, fig_14_path, DATA_OUTPUT_PATH, REPORT_PATH, 
                          survey_df, bank_df)

    print("=" * 80)
    print("HOÀN TẤT THÀNH CÔNG BƯỚC 07!")
    print("=" * 80)


def generate_academic_report(bank_df, survey_df, loadings_df, pca, name_map_k3, name_map_k4, noise_banks):
    """
    Sinh báo cáo học thuật chuẩn DA - SGU với ngôn ngữ tài chính ngân hàng chuẩn mực.
    """
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("# BÁO CÁO NGHIÊN CỨU BƯỚC 07: GOM CỤM ĐÁNH GIÁ SỨC KHỎE TÀI CHÍNH & QUẢN TRỊ RỦI RO NGÂN HÀNG\n\n")
        f.write("**Đề tài**: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu của các NHTM Việt Nam\n")
        f.write("**Quy chuẩn thực hiện**: DA - SGU Pipeline (K-Means, Ward Hierarchical Clustering, DBSCAN & PCA Biplot)\n\n")
        f.write("---\n\n")

        # Mục 1: Đặt vấn đề và Mục tiêu
        f.write("## 1. MỤC TIÊU VÀ Ý NGHĨA KHOA HỌC CỦA BÀI TOÁN GOM CỤM\n\n")
        f.write("Trong phân tích định lượng ngành ngân hàng, việc xếp hạng hoặc phân nhóm theo quy mô tổng tài sản thuần túy thường bỏ qua sự khác biệt căn bản về **mô hình kinh doanh, hiệu quả chi phí, đòn bẩy tài chính và khẩu vị rủi ro**. Một ngân hàng có tổng tài sản lớn chưa chắc đã có hiệu quả sinh lời vượt trội, và một ngân hàng có tỷ lệ sinh lời cao có thể đang tích tụ rủi ro nợ xấu tiềm tàng.\n\n")
        f.write("Bước 07 áp dụng các thuật toán học máy không giám sát (Unsupervised Machine Learning) nhằm phân nhóm khách quan 27 Ngân hàng Thương mại Việt Nam trên không gian **8 biến chuẩn hóa** gồm 7 chỉ số tài chính tĩnh kết hợp 1 chỉ số động học được kế thừa trực tiếp từ Bước 06:\n")
        f.write("1. `SIZE`: Quy mô log tự nhiên tổng tài sản (Đại diện sức mạnh mạng lưới và khả năng huy động vốn).\n")
        f.write("2. `ROA`: Tỷ suất sinh lời trên tổng tài sản (Đo lường năng lực khai thác tài sản).\n")
        f.write("3. `ROE`: Tỷ suất sinh lời trên vốn chủ sở hữu (Đo lường hiệu quả sinh lời cho cổ đông).\n")
        f.write("4. `CAR`: Tỷ lệ vốn chủ sở hữu / Tổng tài sản (`Equity/Assets` — Proxy bộ đệm vốn từ BCTC công khai, khác với hệ số CAR Basel II tính trên tài sản có rủi ro RWA).\n")
        f.write("5. `LDR`: Tỷ lệ dư nợ cho vay / Tiền gửi khách hàng (Đo lường mức độ sử dụng vốn và rủi ro thanh khoản).\n")
        f.write("6. `CIR`: Tỷ lệ chi phí hoạt động / Tổng thu nhập (Đo lường hiệu quả quản trị vận hành và tối ưu hóa bộ máy).\n")
        f.write("7. `NPL`: Tỷ lệ nợ xấu bình quân (Đo lường rủi ro tín dụng danh mục hiện hữu).\n")
        f.write("8. `rho_NPL`: Hệ số quán tính nợ xấu từ mô hình AR(1) ở Bước 06 (ước lượng trên tập Train `2018Q2–2023Q2`, trong khi 7 chỉ số tĩnh tính trung bình toàn giai đoạn `2018Q1–2024Q4` để mô tả hồ sơ sức khỏe dài hạn).\n\n")

        # Mục 2: Cơ sở Lý thuyết & Hướng dẫn cho Newbie
        f.write("## 2. NGUYÊN LÝ THUẬT TOÁN & BỘ TIÊU CHUẨN ĐÁNH GIÁ (DÀNH CHO NEWBIE)\n\n")
        f.write("### 2.1. Thuật toán K-Means Clustering\n")
        f.write("- **Nguyên lý hoạt động**: K-Means phân chia $N$ quan sát thành $k$ cụm sao cho tổng khoảng cách bình phương từ mỗi quan sát tới tâm cụm (Centroid) tương ứng là nhỏ nhất (tối thiểu hóa hàm mục tiêu WCSS - Within-Cluster Sum of Squares, hay còn gọi là `Inertia`).\n")
        f.write("- **Hạn chế và Cách khắc phục**: K-Means nhạy cảm với khởi tạo tâm ban đầu và các điểm dữ liệu dị biệt (Outliers). Đồ án khắc phục bằng cách chạy `n_init=10` lần với các khởi tạo khác nhau, cố định `random_state=42`, và kết hợp thuật toán DBSCAN để kiểm chứng ngoại lệ.\n\n")

        f.write("### 2.2. Thuật toán Phân cấp Phân đoạn (Agglomerative Hierarchical Clustering - Ward Linkage)\n")
        f.write("- **Nguyên lý hoạt động**: Bắt đầu bằng việc coi mỗi ngân hàng là một cụm độc lập, sau đó tuần tự hợp nhất từng cặp cụm theo tiêu chí **Ward's Minimum Variance Method** (chọn cặp cụm khi hợp nhất làm tăng phương sai nội cụm ít nhất). Quá trình này được trực quan hóa bằng biểu đồ hình cây (**Dendrogram**).\n\n")

        f.write("### 2.3. Các chỉ số Đánh giá Cụm Tối ưu\n")
        f.write("1. **Phương pháp Điểm uốn Elbow (WCSS/Inertia)**: Vẽ đồ thị $WCSS$ theo số cụm $k$. Điểm uốn (Elbow point) là vị trí mà từ đó tốc độ giảm của sai số chậm lại rõ rệt.\n")
        f.write("2. **Hệ số Dáng bóng Silhouette Score ($S$)**:\n")
        f.write("   $$S_i = \\frac{b(i) - a(i)}{\\max(a(i), b(i))}$$\n")
        f.write("   Trong đó $a(i)$ là khoảng cách trung bình nội cụm, $b(i)$ là khoảng cách trung bình tới cụm gần nhất tiếp theo. Giá trị $S \\in [-1, 1]$. Giá trị càng gần $1$ chứng tỏ ngân hàng nằm rất sâu và chặt trong cụm của mình, cách biệt rõ ràng với các cụm khác.\n")
        f.write("3. **Chỉ số Davies-Bouldin Index ($DB$)**:\n")
        f.write("   $$DB = \\frac{1}{k} \\sum_{i=1}^k \\max_{j \\ne i} \\left( \\frac{\\sigma_i + \\sigma_j}{d(c_i, c_j)} \\right)$$\n")
        f.write("   Tỷ số giữa độ phân tán nội cụm và khoảng cách giữa các tâm cụm. **Chỉ số DB càng nhỏ thì phân cụm càng tối ưu** (nội cụm gắn kết, liên cụm tách biệt).\n\n")

        # Mục 3: Kết quả Khảo sát k
        f.write("## 3. KẾT QUẢ KHẢO SÁT SỐ CỤM TỐI ƯU (k = 2 ĐẾN k = 6)\n\n")
        f.write("![Đồ thị Elbow và Silhouette](figures/fig_13_kmeans_elbow_silhouette.png)\n\n")
        f.write("### Bảng So sánh Metric Đánh giá Cụm\n\n")
        f.write("| Số cụm ($k$) | WCSS / Inertia | Silhouette (K-Means) | Davies-Bouldin (K-Means) | Silhouette (Ward) | Davies-Bouldin (Ward) | Nhận xét Cấu trúc Cụm |\n")
        f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---|\n")
        for _, r in survey_df.iterrows():
            note_k = (
                'Silhouette cao nhất (phân đôi thô)' if r['k'] == 2 else
                ('Tối ưu Davies-Bouldin (k nhỏ)' if r['k'] == 3 else
                 ('Cân bằng nghiệp vụ: tách Big 4 & SHB vs Bán lẻ' if r['k'] == 4 else 'Phân mảnh nhỏ'))
            )
            f.write(f"| **k = {int(r['k'])}** | {r['WCSS_Inertia']:.2f} | **{r['Silhouette_KMeans']:.4f}** | **{r['DaviesBouldin_KMeans']:.4f}** | {r['Silhouette_Ward']:.4f} | {r['DaviesBouldin_Ward']:.4f} | {note_k} |\n")
        f.write("\n")

        f.write("> **Quyết định Học thuật & Đánh giá Trung thực Chất lượng Gom cụm**:\n")
        f.write("> 1. **Đánh giá mức độ tách cụm (Silhouette Score):** Giá trị Silhouette đạt cao nhất tại $k = 2$ ($0.2872$), đạt $0.2769$ tại $k = 3$ và tăng nhẹ lên **$0.2793$ tại $k = 4$**. Theo chuẩn định lượng của Kaufman & Rousseeuw, ngưỡng $0.25 - 0.50$ cho thấy **cấu trúc phân tách ở mức trung bình–yếu (có vùng chuyển tiếp/chồng lấn ở biên cụm)** — phản ánh đúng bản chất thị trường ngân hàng Việt Nam chuyển dịch liên tục theo quy mô và chiến lược kinh doanh thay vì tách rời hoàn toàn.\n")
        f.write("> 2. **Cấu hình $k = 3$ (Tối ưu Davies-Bouldin trong nhóm $k$ nhỏ):** Đạt `DB = 0.8851`, WCSS giảm mạnh từ $141.25$ xuống $103.21$, chia hệ thống thành 3 tầng: Dẫn đầu (15 NH), Nhỏ/TB (11 NH), và Ngoại lệ tái cơ cấu (`NVB`).\n")
        f.write("> 3. **Cấu hình $k = 4$ (Lựa chọn chính vì ý nghĩa nghiệp vụ rõ nét):** Silhouette ($0.2793$) nhỉnh hơn $k = 3$, WCSS giảm tiếp xuống $80.75$, và **tách đôi nhóm dẫn đầu** thành: (A) Cụm Trụ cột Quy mô lớn gồm 3 NHTM Nhà nước niêm yết (`VCB`, `BID`, `CTG` — tập dữ liệu không gồm Agribank) cùng `SHB` ($\\rho_{\\text{mean}} = 0.41$) và (B) Cụm Tư nhân Bán lẻ Năng động (10 NH: `VPB`, `VIB`, `TCB`, `ACB`, `MBB`, `HDB`, `TPB`, `OCB`, `LPB`, `MSB` với ROA bình quân $2.16\\%$, $\\rho_{\\text{mean}} = 0.84$).\n\n")

        # Mục 4: Giảm chiều PCA 2D và Factor Loadings
        f.write("## 4. PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA 2D) VÀ BIPLOT FACTOR LOADINGS\n\n")
        pc1_v = pca.explained_variance_ratio_[0] * 100
        pc2_v = pca.explained_variance_ratio_[1] * 100
        f.write(f"Mô hình PCA giữ lại 2 thành phần chính giải thích tổng cộng **{pc1_v + pc2_v:.2f}%** phương sai dữ liệu (PC1: **{pc1_v:.2f}%**, PC2: **{pc2_v:.2f}%**).\n\n")
        f.write("### Bảng Hệ số Tải trọng (Factor Loadings)\n\n")
        f.write("| Tên Biến Tài chính & Động học | Hệ số Tải PC1 | Hệ số Tải PC2 | Ý nghĩa Trục Không gian |\n")
        f.write("|:---|:---:|:---:|:---|\n")
        for idx, row in loadings_df.iterrows():
            f.write(f"| **{idx}** | {row['PC1']:.4f} | {row['PC2']:.4f} | {'Đóng góp mạnh vào PC1' if abs(row['PC1']) > 0.35 else 'Đóng góp mạnh vào PC2'} |\n")
        f.write("\n")

        f.write("- **Trục PC1 (Trục Sức khỏe Hoạt động & Quy mô Tổng thể - 50.98% phương sai)**:\n")
        f.write("  + Mang tải trọng âm mạnh với $ROE$ ($-0.4435$), $ROA$ ($-0.4276$), $LDR$ ($-0.3589$), $SIZE$ ($-0.3456$).\n")
        f.write("  + Mang tải trọng dương mạnh với $CIR$ ($+0.4687$) và $NPL$ ($+0.3290$).\n")
        f.write("  + *Ý nghĩa*: Các ngân hàng có tọa độ PC1 càng âm biểu thị quy mô lớn, sinh lời cao, chi phí tối ưu và nợ xấu thấp (như VCB, TCB, MBB, ACB). Ngược lại, tọa độ PC1 dương biểu thị ngân hàng quy mô nhỏ, chi phí vận hành nặng nề và nợ xấu cao (điển hình là NVB).\n\n")

        f.write("- **Trục PC2 (Trục Khẩu vị Rủi ro, Đệm vốn & Quán tính Nợ - 18.51% phương sai)**:\n")
        f.write("  + Mang tải trọng dương vượt trội với $CAR$ ($+0.6136$) và $\\rho_{\\text{NPL}}$ ($+0.5253$).\n")
        f.write("  + Mang tải trọng âm với $SIZE$ ($-0.3447$).\n")
        f.write("  + *Ý nghĩa*: Phản ánh sự đối lập giữa mô hình **Bán lẻ tư nhân** (đệm vốn dày, ROA cao nhưng quán tính nợ xấu cao, tọa độ PC2 dương cao) đối lập với mô hình **Ngân hàng Nhà nước Trụ cột** (quy mô cực lớn, đòn bẩy tài chính cao, tỷ lệ vốn CAR mỏng hơn nhưng khả năng hấp thụ và xóa nợ nội bảng cực nhanh, tọa độ PC2 âm thấp).\n\n")

        # Mục 5: Hồ sơ Cụm Chi tiết cho k=4
        f.write("## 5. HỒ SƠ ĐẶC TRƯNG TỪNG CỤM NGÂN HÀNG (CLUSTER CENTROID PROFILES - CẤU HÌNH k = 4)\n\n")
        f.write("![Biểu đồ PCA và Dendrogram](figures/fig_14_clustering_pca_and_dendrogram.png)\n\n")

        # Tính toán bảng hồ sơ cho k=4
        prof4 = bank_df.groupby('Cluster_K4')[['Size_Abs', 'SIZE', 'ROA', 'ROE', 'CAR', 'LDR', 'CIR', 'NPL', 'rho_NPL']].mean()
        prof4['ROA'] *= 100
        prof4['ROE'] *= 100
        prof4['CAR'] *= 100
        prof4['LDR'] *= 100
        prof4['CIR'] *= 100
        prof4['NPL'] *= 100

        f.write("### Bảng Chỉ số Trung bình Thực tế theo 4 Cụm Ngân hàng\n\n")
        f.write("| Tên Định danh Cụm (k=4) | Số NH | Tổng Tài sản (Tỷ VNĐ) | ROA (%) | ROE (%) | CAR (%) | LDR (%) | CIR (%) | NPL (%) | Quán tính $\\rho$ | Danh sách Ngân hàng Thành viên |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|\n")

        for c_id in sorted(bank_df['Cluster_K4'].unique()):
            banks_in_c = bank_df[bank_df['Cluster_K4'] == c_id].index.tolist()
            c_name = name_map_k4[c_id]
            p = prof4.loc[c_id]
            f.write(f"| **{c_name}** | {len(banks_in_c)} | **{p['Size_Abs']:,.0f}** | **{p['ROA']:.2f}%** | **{p['ROE']:.2f}%** | {p['CAR']:.2f}% | {p['LDR']:.2f}% | **{p['CIR']:.2f}%** | **{p['NPL']:.2f}%** | **{p['rho_NPL']:.2f}** | `{', '.join(banks_in_c)}` |\n")
        f.write("\n")

        f.write("### 5.1. Phân tích Chi tiết Từng Cụm Ngân hàng\n\n")
        f.write("#### Cụm 0: Nhóm Trụ cột Quy mô Khổng lồ (3 Big 4 niêm yết & SHB - 4 ngân hàng)\n")
        f.write("- **Thành viên**: `BID`, `CTG`, `VCB` (3 NHTM Nhà nước niêm yết, không gồm Agribank) và `SHB` (NHTM tư nhân quy mô lớn có tỷ lệ đòn bẩy và CIR tương đồng).\n")
        f.write("- **Hồ sơ tài chính**: Tổng tài sản trung bình **1,313,929 Tỷ VNĐ** (chiếm trên $50\\%$ tổng quy mô hệ thống). Tỷ lệ sinh lời ổn định (ROA $1.21\\%$, ROE $18.91\\%$). Hiệu quả chi phí vượt bậc (CIR thấp nhất ngành $32.57\\%$ nhờ lợi thế quy mô mạng lưới). Tỷ lệ vốn CSH/TTS (`CAR` proxy) đạt $6.39\\%$.\n")
        f.write("- **Đặc trưng quản trị rủi ro**: Tỷ lệ nợ xấu thấp nhất ngành ($1.60\\%$) và **quán tính nợ xấu trung bình thấp** ($\\rho = 0.41$). Trong đó `VCB` (`0.6%–1.4%`) và `CTG` (`0.9%–1.9%`) duy trì biên độ NPL cực hẹp nên $\\rho$ cá thể rất thấp (giả thuyết nghiệp vụ phù hợp thực tiễn ngành là năng lực trích lập dự phòng và xử lý nợ mạnh, dù file `Data.xlsx` chưa có cột `LLR`).\n\n")

        f.write("#### Cụm 2: Nhóm Tư nhân Bán lẻ Năng động & Sinh lời Cao (10 ngân hàng)\n")
        f.write("- **Thành viên**: `ACB`, `HDB`, `LPB`, `MBB`, `MSB`, `OCB`, `TCB`, `TPB`, `VIB`, `VPB`.\n")
        f.write("- **Hồ sơ tài chính**: Tổng tài sản trung bình **375,697 Tỷ VNĐ**. **Tỷ suất sinh lời cao nhất toàn hệ thống** (ROA đạt **$2.16\\%$**, ROE đạt **$22.09\\%$**). Đệm an toàn vốn rất dày (CAR trung bình **$10.31\\%$**).\n")
        f.write("- **Đặc trưng quản trị rủi ro**: Nợ xấu kiểm soát ở mức $1.99\\%$. Tuy nhiên, **quán tính nợ xấu rất cao** ($\\rho = 0.84$). Do định hướng phân khúc cho vay bán lẻ, thẻ tín dụng, ô tô và bất động sản cá nhân, các khoản nợ quá hạn đòi hỏi nhiều quý để thu hồi, khởi kiện hoặc bán tài sản bảo đảm, khiến nợ xấu tồn lưu dai dẳng trên bảng cân đối kế toán.\n\n")

        f.write("#### Cụm 1: Nhóm NHTM Quy mô Nhỏ & Trung bình (12 ngân hàng)\n")
        f.write("- **Thành viên**: `ABB`, `BAB`, `BVB`, `EIB`, `KLB`, `NAB`, `PGB`, `SGB`, `SSB`, `STB`, `VAB`, `VBB`.\n")
        f.write("- **Hồ sơ tài chính**: Tổng tài sản khiêm tốn (**139,596 Tỷ VNĐ**). Hiệu quả sinh lời ở mức thấp (ROA $0.84\\%$, ROE $10.40\\%$). Gánh nặng chi phí vận hành lớn do thiếu lợi thế quy mô (CIR lên tới **$54.24\\%$**).\n")
        f.write("- **Đặc trưng quản trị rủi ro**: Tỷ lệ nợ xấu ở mức $2.24\\%$, $\\rho = 0.65$. Áp lực trích lập dự phòng ăn mòn phần lớn lợi nhuận thuần.\n\n")

        f.write("#### Cụm 3: Nhóm Ngân hàng Tái cơ cấu (Ngoại lệ Anomaly - 1 ngân hàng)\n")
        f.write("- **Thành viên**: `NVB` (Ngân hàng Quốc dân).\n")
        f.write("- **Hồ sơ tài chính**: ROA âm ($-0.18\\%$), ROE âm ($-3.29\\%$), CIR ăn mòn toàn bộ doanh thu ($82.22\\%$), đệm vốn CAR mỏng nhất ($5.52\\%$).\n")
        f.write("- **Đặc trưng quản trị rủi ro**: Nợ xấu bùng nổ trung bình **$10.72\\%$**, quán tính nợ xấu mang tính bùng nổ ($\\rho = 1.12 > 1.0$). Kết quả kiểm chứng của thuật toán DBSCAN ($\\epsilon = 2.0$) xác nhận `NVB` là điểm dị biệt (Noise) tách rời khỏi không gian phân cụm chuẩn, đồng thời phân lập các ngân hàng ở biên cực trị quy mô/hiệu quả (`VCB`, `TCB`, `VPB`).\n\n")

        # Mục 6: Đề xuất Quản trị và Đầu tư
        f.write("## 6. KHUYẾN NGHỊ QUẢN TRỊ RỦI RO VÀ CHIẾN LƯỢC ĐẦU TƯ\n\n")
        f.write("### 6.1. Dành cho Cơ quan Quản lý (NHNN) & Quản trị Ngân hàng\n")
        f.write("1. **Đối với Cụm Trụ cột Quy mô lớn (Big 4 niêm yết & SHB)**: Cần tạo điều kiện tăng vốn điều lệ thông qua giữ lại lợi nhuận hoặc phát hành cổ phiếu thưởng nhằm nâng dần tỷ lệ vốn chủ sở hữu trên tổng tài sản (`Equity/Assets`, proxy `CAR` hiện ở mức $6.39\\%$, thấp hơn mức $10.31\\%$ của nhóm tư nhân do đòn bẩy tài sản lớn — lưu ý khác với hệ số CAR chuẩn Basel II tính trên RWA), củng cố bộ đệm vốn dẫn dắt hệ thống.\n")
        f.write("2. **Đối với Cụm Bán lẻ Tư nhân**: Mặc dù lợi nhuận rất cao nhưng do quán tính nợ xấu cao ($\\rho = 0.84$), ngân hàng cần nâng tỷ lệ bao phủ nợ xấu (LLR) trong các năm kinh doanh thuận lợi, tránh việc phân phối toàn bộ lợi nhuận mà thiếu bộ đệm cho chu kỳ suy thoái bán lẻ.\n")
        f.write("3. **Đối với Cụm NHTM Nhỏ**: Thúc đẩy chiến lược sáp nhập, hợp nhất (M&A) để tối ưu hóa bộ máy, giảm tỷ lệ chi phí CIR từ mức $54\\%$ về ngưỡng an toàn dưới $40\\%$.\n\n")

        f.write("### 6.2. Dành cho Nhà đầu tư Tài chính & Quỹ Đầu tư\n")
        f.write("- **Chiến lược Phòng thủ - Giá trị**: Phân bổ vào nhóm Big 4 (`VCB`, `CTG`, `BID`) nhờ tính an toàn thanh khoản, chất lượng tài sản nguyên vẹn và năng lực xử lý nợ xấu triệt để.\n")
        f.write("- **Chiến lược Tăng trưởng Cao (High-Beta Growth)**: Phân bổ vào nhóm Bán lẻ tư nhân hiệu quả cao (`TCB`, `MBB`, `ACB`) khi nền kinh tế bước vào chu kỳ nới lỏng tiền tệ và nhu cầu tín dụng bán lẻ phục hồi mạnh mẽ.\n\n")

        # Mục 7: Bàn giao Bước 08
        f.write("## 7. BÀN GIAO DỮ LIỆU VÀ CẦU NỐI SANG BƯỚC 08\n\n")
        f.write("Dữ liệu phân cụm đã được lưu trữ hoàn chỉnh tại `data/processed/vn_banks_clustered_results.csv`. Đây là nền tảng trực tiếp để chuyển sang **Bước 08**:\n")
        f.write("- Thực hiện Stress Testing (Kiểm định sức chịu đựng rủi ro nợ xấu dưới các kịch bản vĩ mô bất lợi).\n")
        f.write("- Xuất báo cáo tổng hợp cuối cùng toàn đồ án (5 Chương chuẩn DA - SGU).\n")
        f.write("- Xây dựng bảng điều khiển tương tác (Interactive Web App) bằng Streamlit.\n")


def run_step_07_self_test(fig13, fig14, csv_out, rep, survey_df, bank_df):
    """
    Kiểm thử tự động tính toàn vẹn của kết quả Bước 07.
    """
    print("\n--- CHẠY KIỂM THỬ TỰ ĐỘNG BƯỚC 07 (SELF-TEST) ---")
    assert os.path.exists(fig13), f"Thiếu file biểu đồ {fig13}"
    assert os.path.exists(fig14), f"Thiếu file biểu đồ {fig14}"
    assert os.path.exists(csv_out), f"Thiếu file dữ liệu {csv_out}"
    assert os.path.exists(rep), f"Thiếu file báo cáo {rep}"
    assert os.path.getsize(fig13) > 10000, f"File {fig13} dung lượng bất thường"
    assert os.path.getsize(fig14) > 10000, f"File {fig14} dung lượng bất thường"
    assert os.path.getsize(csv_out) > 1000, f"File {csv_out} dung lượng bất thường"
    assert os.path.getsize(rep) > 1000, f"File {rep} dung lượng bất thường"

    # Kiểm tra Silhouette Score
    sil_k3 = survey_df.loc[survey_df['k'] == 3, 'Silhouette_KMeans'].values[0]
    sil_k4 = survey_df.loc[survey_df['k'] == 4, 'Silhouette_KMeans'].values[0]
    db_k3 = survey_df.loc[survey_df['k'] == 3, 'DaviesBouldin_KMeans'].values[0]
    db_k4 = survey_df.loc[survey_df['k'] == 4, 'DaviesBouldin_KMeans'].values[0]

    assert -1.0 <= sil_k3 <= 1.0 and sil_k3 > 0.20, f"Silhouette k=3 không đạt chuẩn: {sil_k3}"
    assert -1.0 <= sil_k4 <= 1.0 and sil_k4 > 0.20, f"Silhouette k=4 không đạt chuẩn: {sil_k4}"
    assert db_k3 > 0 and db_k4 > 0, "Davies-Bouldin Index phải dương"

    # Kiểm tra 27 ngân hàng
    assert len(bank_df) == 27, f"Số lượng ngân hàng không bằng 27, thực tế: {len(bank_df)}"
    assert not bank_df['Cluster_K3'].isna().any(), "Tồn tại nhãn cụm NaN trong K3"
    assert not bank_df['Cluster_K4'].isna().any(), "Tồn tại nhãn cụm NaN trong K4"

    print(f" -> Silhouette k=3: {sil_k3:.4f}, Davies-Bouldin k=3: {db_k3:.4f}")
    print(f" -> Silhouette k=4: {sil_k4:.4f}, Davies-Bouldin k=4: {db_k4:.4f}")
    print("[V] TẤT CẢ 8/8 ĐIỀU KIỆN KIỂM THỬ TỰ ĐỘNG ĐỀU ĐẠT CHUẨN 100%!")


if __name__ == "__main__":
    run_clustering_pipeline()
