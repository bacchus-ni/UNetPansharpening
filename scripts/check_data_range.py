import rasterio
import numpy as np
from pathlib import Path
from tqdm import tqdm
import math

# ================= 配置 =================
# 指向你的训练数据或真实数据目录
DATA_DIR = "data/train"  
# =======================================

def get_recommended_max(global_max):
    """根据统计的最大值，推断传感器的物理位深"""
    if global_max <= 1.0:
        return 1.0, "Float (0-1)", "⚠️ 数据似乎已经被归一化过了，fixed_max 应设为 1.0"
    elif global_max <= 255:
        return 255.0, "8-bit", "普通图像格式"
    elif global_max <= 1023:
        return 1023.0, "10-bit", "早期卫星数据"
    elif global_max <= 2047:
        return 2047.0, "11-bit", "WorldView-2/3, IKONOS, QuickBird (最常见)"
    elif global_max <= 4095:
        return 4095.0, "12-bit", "Pleiades, GF-1/2, Sentinel-2 (部分处理)"
    elif global_max <= 16383:
        return 16383.0, "14-bit", "Landsat-8 (RAW)"
    elif global_max <= 65535:
        return 65535.0, "16-bit", "完整 uint16 范围"
    else:
        return global_max, "Unknown", "数值异常大，请检查数据"

def main():
    root = Path(DATA_DIR)
    # 搜索所有的 tif 文件
    files = list(root.glob("*.tif"))
    
    if not files:
        print(f"❌ 错误: 在 {root} 下没有找到 .tif 文件")
        return

    print(f"🔍 正在扫描 {len(files)} 个文件以确定数值范围...")
    
    global_max = 0
    global_min = float('inf')
    sample_val = 0
    
    # 遍历文件
    for f in tqdm(files):
        with rasterio.open(f) as src:
            # 读取数据 (自动转 numpy)
            img = src.read()
            
            curr_max = img.max()
            curr_min = img.min()
            
            if curr_max > global_max:
                global_max = curr_max
            if curr_min < global_min:
                global_min = curr_min
                
            # 记录一个非零样本看看是不是 float
            if sample_val == 0 and curr_max > 0:
                sample_val = curr_max

    print("\n" + "="*40)
    print(f"📊 扫描结果 ({DATA_DIR})")
    print("="*40)
    print(f"📉 全局最小值: {global_min}")
    print(f"📈 全局最大值: {global_max}")
    print(f"ℹ️  数据类型示例: {type(sample_val)} (Value: {sample_val})")
    
    rec_max, bit_depth, desc = get_recommended_max(global_max)
    
    print("-" * 40)
    print(f"💡 AI研究员诊断结论:")
    print(f"   该数据属于: 【{bit_depth}】")
    print(f"   说明: {desc}")
    print(f"✅ 建议 config.yaml 中 fixed_max 设为: 【{rec_max}】")
    print("="*40)

    # 警告检查
    if global_max > 0 and global_max < 100:
        print("⚠️ 警告：最大值非常小但大于1。请确认数据是否被除了某个奇怪的数值？")
    if global_max > 2048 and global_max < 3000:
        print("⚠️ 注意：最大值略高于 2047，可能是 12-bit 数据 (4095)。")

if __name__ == "__main__":
    main()