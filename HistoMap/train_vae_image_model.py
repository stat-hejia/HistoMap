"""
VAE + 图像特征增强模型
结合 VAE Encoder 和图像特征进行坐标预测
"""
import os
import sys
import io
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import random
import pickle
warnings.filterwarnings('ignore')

# 设置UTF-8编码（只在未设置时）
if sys.platform == 'win32':
    if not isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    if not isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

print("="*80)
print("训练VAE+图像特征增强模型")
print("="*80)


# ============= VAE Encoder =============

class VAEEncoder(nn.Module):
    """VAE Encoder - 用于特征提取和降维"""
    def __init__(self, input_dim, latent_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.encoder(x)


# ============= 导入必要的函数 =============

from train_image_enhanced_model import (
    load_data_with_image_features,
    calculate_metrics,
    calculate_per_sample_metrics,
    visualize_spatial_consistency,
    visualize_per_spot_metrics,
    visualize_pcc_comparison,
    visualize_per_sample_metrics
)


def extract_features(encoder, features, device, batch_size=512):
    """使用 VAE Encoder 提取特征"""
    print("\n提取深度特征...")
    encoder.eval()
    all_features = []

    with torch.no_grad():
        for i in tqdm(range(0, len(features), batch_size), desc="Extracting features"):
            batch = torch.FloatTensor(features[i:i+batch_size]).to(device)
            deep_features = encoder(batch).cpu().numpy()
            all_features.append(deep_features)

    return np.vstack(all_features)


# ============= 主程序 =============

def main():
    # 设置随机种子
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # 配置
    USE_IMAGE_FEATURES = True
    IMAGE_AGGREGATION = 'mean'

    print(f"\n配置:")
    print(f"  使用图像特征: {USE_IMAGE_FEATURES}")
    print(f"  聚合方式: {IMAGE_AGGREGATION}")
    print(f"  架构: 基因表达 + 图像特征 → VAE Encoder → 随机森林")

    # 加载数据集划分
    print("\n加载数据集划分...")
    df = pd.read_excel('dataset_split.xlsx', sheet_name='Dataset Split')
    train_samples = df[df['split'] == 'train'].to_dict('records')
    val_samples = df[df['split'] == 'val'].to_dict('records')

    print(f"  Train: {len(train_samples)}, Val: {len(val_samples)}")

    # 准备基因列表
    print("\n准备基因列表...")
    subset_samples = train_samples[:min(10, len(train_samples))]
    all_genes = set()

    for sample in tqdm(subset_samples, desc="Collecting genes"):
        try:
            sample_path = sample['sample_path']
            files = os.listdir(sample_path)
            st_data_file = [f for f in files if 'st_data' in f and f.endswith('.csv')][0]
            st_data = pd.read_csv(os.path.join(sample_path, st_data_file), index_col=0)
            all_genes.update(st_data.index)
        except Exception as e:
            print(f"  Warning: {e}")
            continue

    print(f"  Found {len(all_genes)} unique genes")

    # 选择基因
    all_genes = sorted(list(all_genes))
    max_genes = 3000
    if len(all_genes) > max_genes:
        selected_genes = random.sample(all_genes, max_genes)
        selected_genes = sorted(selected_genes)
    else:
        selected_genes = all_genes

    print(f"  Selected {len(selected_genes)} genes")

    # 保存选定的基因列表
    with open('selected_genes_vae_img.pkl', 'wb') as f:
        pickle.dump(selected_genes, f)
    print("  OK 保存基因列表到 selected_genes_vae_img.pkl")

    # 创建标准化器
    expr_scaler = StandardScaler()
    img_scaler = StandardScaler()

    # 加载数据
    train_expr, train_img_feat, train_coords, train_sample_indices = load_data_with_image_features(
        train_samples, selected_genes, expr_scaler, img_scaler,
        is_train=True, use_image_features=USE_IMAGE_FEATURES,
        aggregation=IMAGE_AGGREGATION, dataset_name='train'
    )
    val_expr, val_img_feat, val_coords, val_sample_indices = load_data_with_image_features(
        val_samples, selected_genes, expr_scaler, img_scaler,
        is_train=False, use_image_features=USE_IMAGE_FEATURES,
        aggregation=IMAGE_AGGREGATION, dataset_name='val'
    )

    # 保存标准化器
    with open('expr_scaler_vae_img.pkl', 'wb') as f:
        pickle.dump(expr_scaler, f)
    with open('img_scaler_vae_img.pkl', 'wb') as f:
        pickle.dump(img_scaler, f)
    print("  OK 保存标准化器")

    # ============= 合并特征 =============

    print("\n合并特征...")
    if USE_IMAGE_FEATURES:
        train_combined = np.hstack([train_expr, train_img_feat])
        val_combined = np.hstack([val_expr, val_img_feat])
        print(f"  合并特征维度: {train_combined.shape[1]}")
        print(f"    - 基因表达: {train_expr.shape[1]}")
        print(f"    - 图像特征: {train_img_feat.shape[1]}")
    else:
        train_combined = train_expr
        val_combined = val_expr
        print(f"  仅使用基因表达特征: {train_combined.shape[1]}")

    # ============= 训练 VAE Encoder =============

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    input_dim = train_combined.shape[1]
    latent_dim = 256
    encoder = VAEEncoder(input_dim=input_dim, latent_dim=latent_dim).to(device)

    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"  Encoder parameters: {total_params:,}")

    # 训练 encoder（无监督预训练）
    print("\n预训练 VAE Encoder...")

    # 创建一个简单的解码器用于预训练
    decoder = nn.Linear(latent_dim, input_dim).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)

    from torch.utils.data import TensorDataset, DataLoader
    train_dataset = TensorDataset(torch.FloatTensor(train_combined))
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    encoder.train()
    decoder.train()
    n_epochs = 10

    for epoch in range(n_epochs):
        total_loss = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)

            # 简单的重构损失
            features = encoder(batch_x)
            reconstructed = decoder(features)
            loss = torch.nn.functional.mse_loss(reconstructed, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch+1}/{n_epochs} | Loss: {avg_loss:.6f}")

    # 保存 encoder
    torch.save(encoder.state_dict(), 'vae_encoder_vae_img.pth')
    print("  OK 保存 encoder 到 vae_encoder_vae_img.pth")

    # ============= 提取特征 =============

    train_features = extract_features(encoder, train_combined, device)
    val_features = extract_features(encoder, val_combined, device)

    print(f"\n深度特征维度: {train_features.shape[1]}")

    # ============= 训练随机森林 =============

    print("\n训练随机森林...")

    print("  训练 X 坐标模型...")
    rf_x = RandomForestRegressor(
        n_estimators=200,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=seed,
        verbose=1
    )
    rf_x.fit(train_features, train_coords[:, 0])

    print("  训练 Y 坐标模型...")
    rf_y = RandomForestRegressor(
        n_estimators=200,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=seed,
        verbose=1
    )
    rf_y.fit(train_features, train_coords[:, 1])

    # 保存随机森林模型
    with open('rf_x_vae_img.pkl', 'wb') as f:
        pickle.dump(rf_x, f)
    with open('rf_y_vae_img.pkl', 'wb') as f:
        pickle.dump(rf_y, f)
    print("  OK 保存随机森林模型")

    # ============= 验证 =============

    print("\n验证模型...")

    # 预测
    pred_x = rf_x.predict(val_features)
    pred_y = rf_y.predict(val_features)
    pred_coords = np.column_stack([pred_x, pred_y])

    # 计算所有评价指标
    print("\n计算评价指标...")
    metrics = calculate_metrics(val_coords, pred_coords, val_sample_indices)

    # 打印详细结果
    print("\n" + "="*80)
    print("验证结果 - 详细评价指标")
    print("="*80)

    print("\n【R² Score】")
    print(f"  X 坐标:        {metrics['R2_X']:.4f}")
    print(f"  Y 坐标:        {metrics['R2_Y']:.4f}")
    print(f"  平均:          {metrics['R2_Mean']:.4f}")

    print("\n【Pearson 相关系数 (PCC)】")
    print(f"  X 坐标:        {metrics['PCC_X']:.4f} (p={metrics['PCC_X_pval']:.2e})")
    print(f"  Y 坐标:        {metrics['PCC_Y']:.4f} (p={metrics['PCC_Y_pval']:.2e})")
    print(f"  平均:          {metrics['PCC_Mean']:.4f}")
    print(f"  整体坐标:      {metrics['PCC_Overall']:.4f}")

    if 'PCC_Normalized_Mean' in metrics:
        print(f"\n  [归一化PCC - 去除样本间尺度差异]")
        print(f"  X 坐标:        {metrics['PCC_Normalized_X']:.4f}")
        print(f"  Y 坐标:        {metrics['PCC_Normalized_Y']:.4f}")
        print(f"  平均:          {metrics['PCC_Normalized_Mean']:.4f}")

    print("\n【Spearman 等级相关系数 (SRCC)】")
    print(f"  X 坐标:        {metrics['SRCC_X']:.4f} (p={metrics['SRCC_X_pval']:.2e})")
    print(f"  Y 坐标:        {metrics['SRCC_Y']:.4f} (p={metrics['SRCC_Y_pval']:.2e})")
    print(f"  平均:          {metrics['SRCC_Mean']:.4f}")
    print(f"  整体坐标:      {metrics['SRCC_Overall']:.4f}")

    print("\n【均方根误差 (RMSE)】")
    print(f"  X 坐标:        {metrics['RMSE_X']:.2f} pixels")
    print(f"  Y 坐标:        {metrics['RMSE_Y']:.2f} pixels")
    print(f"  平均:          {metrics['RMSE_Mean']:.2f} pixels")

    print("\n【欧氏距离误差】")
    print(f"  平均误差:      {metrics['Mean_Euclidean_Error']:.2f} pixels")
    print(f"  中位数误差:    {metrics['Median_Euclidean_Error']:.2f} pixels")
    print(f"  标准差:        {metrics['Std_Euclidean_Error']:.2f} pixels")

    # 保存验证结果
    with open('val_results_vae_img.pkl', 'wb') as f:
        pickle.dump(metrics, f)
    print("\nOK 保存评价指标到 val_results_vae_img.pkl")

    # 保存预测结果
    predictions = {
        'true_coords': val_coords,
        'pred_coords': pred_coords,
        'metrics': metrics
    }
    with open('predictions_vae_img.pkl', 'wb') as f:
        pickle.dump(predictions, f)
    print("OK 保存预测结果到 predictions_vae_img.pkl")

    # 计算每个样本的指标
    print("\n计算每个样本的指标...")
    per_sample_df = calculate_per_sample_metrics(
        val_samples, val_coords, pred_coords, val_sample_indices
    )

    # 保存per-sample指标
    per_sample_df.to_csv('per_sample_metrics_vae_img.csv', index=False)
    print(f"OK 保存每个样本指标到 per_sample_metrics_vae_img.csv")

    # 打印前几个样本的结果
    print("\n前5个样本的PCC和归一化RMSE:")
    print(per_sample_df[['sample_name', 'n_spots', 'PCC_Mean', 'RMSE_Norm_Mean']].head())

    # 生成可视化
    print("\n生成空间一致性可视化...")
    visualize_spatial_consistency(val_coords, pred_coords, output_dir='visualizations_vae_img')

    print("\n生成每个spot的误差可视化...")
    visualize_per_spot_metrics(val_coords, pred_coords, output_dir='visualizations_vae_img')

    print("\n生成每个样本的指标可视化...")
    visualize_per_sample_metrics(per_sample_df, output_dir='visualizations_vae_img')

    print("\n生成PCC对比可视化（整体 vs 归一化 vs 每个样本）...")
    visualize_pcc_comparison(metrics, per_sample_df, output_dir='visualizations_vae_img')

    print("\n" + "="*80)
    print(f"OK 训练完成! 验证 R² = {metrics['R2_Mean']:.4f}")
    print("="*80)
    print("\n保存的文件:")
    print("  模型文件:")
    print("    - selected_genes_vae_img.pkl (基因列表)")
    print("    - expr_scaler_vae_img.pkl (表达标准化器)")
    print("    - img_scaler_vae_img.pkl (图像特征标准化器)")
    print("    - vae_encoder_vae_img.pth (VAE Encoder)")
    print("    - rf_x_vae_img.pkl (X坐标随机森林)")
    print("    - rf_y_vae_img.pkl (Y坐标随机森林)")
    print("  结果文件:")
    print("    - val_results_vae_img.pkl (评价指标)")
    print("    - predictions_vae_img.pkl (预测结果)")
    print("    - per_sample_metrics_vae_img.csv (每个样本的指标)")
    print("  可视化文件:")
    print("    - visualizations_vae_img/spatial_distribution_comparison.png")
    print("    - visualizations_vae_img/correlation_scatter.png")
    print("    - visualizations_vae_img/error_distribution.png")
    print("    - visualizations_vae_img/per_spot_error_boxplot.png")
    print("    - visualizations_vae_img/per_spot_error_histogram.png")
    print("    - visualizations_vae_img/per_spot_error_spatial.png")
    print("    - visualizations_vae_img/pcc_comparison_overall_vs_persample.png")
    print("    - visualizations_vae_img/per_sample_pcc_boxplot.png")
    print("    - visualizations_vae_img/per_sample_rmse_boxplot.png")
    print("    - visualizations_vae_img/per_sample_pcc_vs_rmse.png")
    print("    - visualizations_vae_img/per_sample_barplot.png")


if __name__ == "__main__":
    main()
