import os
import argparse
import numpy as np
import rasterio
import pandas as pd
from tqdm import tqdm
from pathlib import Path

# 引入刚刚写的指标库
from src.metrics import calc_cc, calc_ssim, calc_sam, calc_ergas, calc_qnr

def read_img(path):
    """读取图像并转为 H, W, C 格式"""
    with rasterio.open(path) as src:
        # rasterio 读取的是 (C, H, W)
        img = src.read()
        # 转为 (H, W, C) 方便计算
        img = img.transpose(1, 2, 0)
    return img.astype(np.float32)

def evaluate_dataset(args):
    # 结果列表
    results = []
    
    # 搜索融合结果
    fused_dir = Path(args.fused_dir)
    fused_files = sorted(list(fused_dir.glob("*.tif")))
    
    if not fused_files:
        print("❌ 未找到融合图像")
        return

    print(f"🚀 开始评估: {args.mode} 模式")
    
    for f_path in tqdm(fused_files):
        # 文件名解析 (格式: M1-2_fused.tif -> ID: M1-2)

        # 融合文件名以 "_" 分割，第一部分是 ID
        # 你可能需要根据实际情况修改这里的逻辑
        file_id = f_path.name.split('_')[0] 
        
        # 读取融合图像
        img_fused = read_img(f_path)
        
        metrics = {"ID": file_id}
        
        if args.mode == "reduced":
            # === 有参考评价 (Wald 协议) ===
            # GT: 原始 MS (data/train 下的 _mul.tif，被视为 GT)
            # 路径示例: data/train/M1-2_mul.tif
            gt_path = Path(args.gt_dir) / f"{file_id}_ymul.tif"
            
            if not gt_path.exists():
                continue
                
            img_gt = read_img(gt_path)
            
            # 确保尺寸一致 (防止padding导致的微小差异)
            h, w, _ = img_gt.shape
            img_fused = img_fused[:h, :w, :]
            
            # 计算指标
            metrics["CC"]    = calc_cc(img_fused, img_gt)
            metrics["SSIM"]  = calc_ssim(img_fused, img_gt)
            metrics["SAM"]   = calc_sam(img_fused, img_gt)
            metrics["ERGAS"] = calc_ergas(img_fused, img_gt, scale=4)
            
        elif args.mode == "full":
            # === 无参考评价 (Full Resolution) ===
            # 需要: 原始 PAN, 原始 MS
            pan_path = Path(args.pan_dir) / f"{file_id}_pan.tif"
            ms_path = Path(args.ms_dir) / f"{file_id}_mul.tif"
            
            if not pan_path.exists() or not ms_path.exists():
                continue
                
            img_pan = read_img(pan_path)
            img_ms  = read_img(ms_path) # 低分 MS
            
            # 确保尺寸一致
            h, w, _ = img_pan.shape
            img_fused = img_fused[:h, :w, :]
            
            # 计算 QNR 体系
            qnr, dl, ds = calc_qnr(img_fused, img_pan, img_ms, scale=4)
            
            metrics["QNR"] = qnr
            metrics["D_lambda"] = dl
            metrics["D_s"] = ds
            
        results.append(metrics)

    # 保存结果到 CSV
    df = pd.DataFrame(results)
    
    # 计算均值
    mean_row = df.mean(numeric_only=True)
    mean_row["ID"] = "AVERAGE"
    # df = df.append(mean_row, ignore_index=True) # pandas 新版已废弃 append
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    
    save_name = f"evaluation_{args.mode}.csv"
    df.to_csv(save_name, index=False)
    
    print("\n📊 评估结果均值:")
    print(mean_row)
    print(f"✅ 详细结果已保存至: {save_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # 模式选择
    parser.add_argument("--mode", type=str, choices=["reduced", "full"], required=True, 
                        help="reduced: 有参考(Wald), full: 无参考(真实)")
    
    # 文件夹路径
    parser.add_argument("--fused_dir", type=str, default="data/test", help="融合结果文件夹")
    
    # 有参考需要的路径
    parser.add_argument("--gt_dir", type=str, default="data/test", help="Ground Truth (原始MS) 文件夹")
    
    # 无参考需要的路径
    parser.add_argument("--pan_dir", type=str, default="data/test", help="原始 PAN 文件夹")
    parser.add_argument("--ms_dir", type=str, default="data/test", help="原始 MS 文件夹")
    
    args = parser.parse_args()
    evaluate_dataset(args)