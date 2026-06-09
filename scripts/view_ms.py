import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
import argparse
import math

# ================= 默认配置 =================
DEFAULT_IMG_PATH = "output/20260114_045746_Diff_CNN_Prior_Guided/inference_Diff_model_ep300_051109/tif/M11-3_diff_fused.tif" 
DEFAULT_SAVE_PATH = "temp/ms_result_2.png"
# 默认 RGB 波段 (红, 绿, 蓝)
DEFAULT_RGB_BANDS = [4, 2, 1] 
# ===========================================

def normalize_percentile(img_data, lower=2, upper=98):
    """自动拉伸函数：让图片亮度正常显示"""
    img_data = img_data.astype(np.float32)
    mins = np.percentile(img_data, lower, axis=(0, 1), keepdims=True)
    maxs = np.percentile(img_data, upper, axis=(0, 1), keepdims=True)
    img_norm = (img_data - mins) / (maxs - mins + 1e-8)
    return np.clip(img_norm, 0, 1)

def check_ms_image(img_path, save_path, mode='diag', rgb_bands=None):
    if rgb_bands is None:
        rgb_bands = DEFAULT_RGB_BANDS

    if not os.path.exists(img_path):
        print(f"❌ 错误: 找不到文件 {img_path}")
        return

    # 1. 读取数据
    with rasterio.open(img_path) as src:
        img = src.read() # [C, H, W]
        count = src.count
        h, w = src.shape
        dtype = src.dtypes[0] 
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # 2. 打印基础信息
    print(f"\n📊 === MS 图像报告 ===")
    print(f"文件: {Path(img_path).name}")
    print(f"模式: {mode}")
    print(f"维度: {img.shape} (Bands, Height, Width)")
    
    # 检查波段索引是否越界
    safe_rgb = []
    for idx in rgb_bands:
        if idx < count:
            safe_rgb.append(idx)
        else:
            print(f"⚠️ RGB索引 {idx} 超出波段数 {count}，已自动替换为 0")
            safe_rgb.append(0)

    # 3. 准备 RGB 数据
    # 取出 RGB 并转置为 [H, W, 3]
    rgb_img = img[safe_rgb, :, :].transpose(1, 2, 0)
    rgb_vis = normalize_percentile(rgb_img)

    # 4. 根据模式绘图
    if mode == 'clean':
        # --- 模式 A: 只输出清晰的 RGB 合成图 ---
        # 使用 imsave 直接保存图像数据
        plt.imsave(save_path, rgb_vis)
        print(f"✅ 已保存纯净 RGB 图: {save_path}")

    else:
        # --- 模式 B: 诊断视图 (统计表 + RGB预览 + 波段拆解) ---
        
        # 打印详细统计
        print("-" * 30)
        print(f"{'Band':<5} | {'Min':<10} | {'Max':<10} | {'Mean':<10} | {'Status'}")
        print("-" * 30)
        
        all_bands_ok = True
        for i in range(count):
            b_min = img[i].min()
            b_max = img[i].max()
            b_mean = img[i].mean()
            status = "✅ OK" if b_max > 0 else "❌ Empty"
            if b_max == 0: all_bands_ok = False
            print(f"{i:<5} | {b_min:<10} | {b_max:<10} | {b_mean:<10.2f} | {status}")
        print("-" * 30)

        if not all_bands_ok:
            print("⚠️ 警告: 发现部分波段为空(全0)，请检查数据源！")

        # 绘图布局
        fig = plt.figure(figsize=(16, 8))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 2])

        # 左侧: RGB 大图
        ax_rgb = fig.add_subplot(gs[0])
        ax_rgb.imshow(rgb_vis)
        ax_rgb.set_title(f"RGB Composite (Bands {safe_rgb})\n(Stretched 2%-98%)", fontsize=14, color='blue')
        ax_rgb.axis('off')

        # 右侧: 单波段拆解
        sub_cols = 4
        sub_rows = math.ceil(count / sub_cols)
        sub_gs = gs[1].subgridspec(sub_rows, sub_cols, hspace=0.3, wspace=0.1)
        
        for i in range(count):
            row = i // sub_cols
            col = i % sub_cols
            ax = fig.add_subplot(sub_gs[row, col])
            
            # 单波段拉伸显示
            band_vis = normalize_percentile(img[i])
            ax.imshow(band_vis, cmap='gray')
            ax.set_title(f"Band {i}", fontsize=10)
            ax.axis('off')

        plt.suptitle(f"MS Image Check: {Path(img_path).name}", fontsize=16)
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 已保存诊断分析图: {save_path}")

    print("👉 请查看保存的图片。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MS 图像查看工具")
    
    parser.add_argument("--img_path", type=str, default=DEFAULT_IMG_PATH, 
                        help="输入的 .tif 文件路径")
    parser.add_argument("--save_path", type=str, default=DEFAULT_SAVE_PATH, 
                        help="输出的 .png 文件路径")
    parser.add_argument("--mode", type=str, choices=['diag', 'clean'], default='clean',
                        help="显示模式: 'diag' (默认,显示波段拆解和统计) 或 'clean' (只显示RGB合成大图)")
    parser.add_argument("--rgb", type=int, nargs=3, default=DEFAULT_RGB_BANDS,
                        help="RGB 波段索引, 例如: --rgb 4 2 1")

    args = parser.parse_args()
    
    check_ms_image(args.img_path, args.save_path, args.mode, args.rgb)