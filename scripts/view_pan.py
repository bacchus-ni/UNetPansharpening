import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
import argparse

# ================= 默认配置 =================
DEFAULT_IMG_PATH = "data/real/M0-1_pan.tif" 
DEFAULT_SAVE_PATH = "temp/pan_result.png"
# ===========================================

def check_pan_image(img_path, save_path, mode='diag'):
    if not os.path.exists(img_path):
        print(f"❌ 错误: 找不到文件 {img_path}")
        return

    # 1. 读取数据
    with rasterio.open(img_path) as src:
        img = src.read(1) # PAN 通常只有1个通道
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # 2. 打印统计信息
    print(f"\n📊 === 图像诊断报告 ===")
    print(f"文件: {Path(img_path).name}")
    print(f"模式: {mode}")
    print(f"尺寸: {img.shape}")
    print(f"最值: Min={img.min()}, Max={img.max()}")

    if img.max() == 0:
        print("❌ 警告: 这张图全黑 (Max=0)。")
        return

    # 3. 数据预处理 (百分比截断拉伸)
    img_float = img.astype(np.float32)
    
    # 自动计算 2% 和 98% 分位数
    lower = np.percentile(img_float, 2)
    upper = np.percentile(img_float, 98)
    
    # 拉伸归一化
    view_stretched = (img_float - lower) / (upper - lower + 1e-8)
    view_stretched = np.clip(view_stretched, 0, 1)

    # 4. 根据模式绘图
    if mode == 'clean':
        # --- 模式 A: 只输出清晰的 PAN 图 ---
        # 使用 imsave 直接保存图像数据，没有坐标轴和白边
        plt.imsave(save_path, view_stretched, cmap='gray')
        print(f"✅ 已保存纯净 PAN 图: {save_path}")

    else:
        # --- 模式 B: 诊断视图 (原始/拉伸/直方图) ---
        raw_vmax = 65535 if 'int16' in str(img.dtype) else 255
        
        plt.figure(figsize=(15, 5))

        # 子图1: 原始视图 
        plt.subplot(1, 3, 1)
        plt.imshow(img_float, cmap='gray', vmin=0, vmax=raw_vmax)
        plt.title(f"Raw View (0-{raw_vmax})\n(Why it looks black)", color='red')
        plt.axis('off')

        # 子图2: 拉伸视图
        plt.subplot(1, 3, 2)
        plt.imshow(view_stretched, cmap='gray')
        plt.title(f"Stretched View (2%-98%)\n(Correct Visual)", color='green')
        plt.axis('off')

        # 子图3: 直方图
        plt.subplot(1, 3, 3)
        plt.hist(img.flatten(), bins=100, range=(0, img.max()*1.2), color='gray', alpha=0.7)
        plt.title("Pixel Histogram")
        plt.axvline(lower, color='r', linestyle='--', label='2% Min')
        plt.axvline(upper, color='g', linestyle='--', label='98% Max')
        plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 已保存诊断分析图: {save_path}")

    print("👉 请查看保存的图片。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PAN 图像查看工具")
    
    parser.add_argument("--img_path", type=str, default=DEFAULT_IMG_PATH, 
                        help="输入的 .tif 文件路径")
    parser.add_argument("--save_path", type=str, default=DEFAULT_SAVE_PATH, 
                        help="输出的 .png 文件路径")
    parser.add_argument("--mode", type=str, choices=['diag', 'clean'], default='clean',
                        help="显示模式: 'diag' (默认,显示直方图和对比) 或 'clean' (只显示清晰大图)")

    args = parser.parse_args()
    
    check_pan_image(args.img_path, args.save_path, args.mode)