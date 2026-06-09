import argparse
import os
import sys
import torch
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import pandas as pd  # [新增] 用于保存 CSV
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

# 添加 src 到路径，确保能导入 model 和 metrics
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from model import DualEncoderUNetFusion
from config import load_config, save_config
# [新增] 导入评价指标函数 (确保 src/metrics.py 存在)
# from metrics import calc_psnr, calc_ssim, calc_sam, calc_ergas, calc_cc, calc_qnr
from metrics import calc_ssim, calc_sam, calc_ergas, calc_cc, calc_qnr

def normalize_percentile(img_data, lower=2, upper=98):
    img_data = img_data.astype(np.float32)
    mins = np.percentile(img_data, lower, axis=(0, 1), keepdims=True)
    maxs = np.percentile(img_data, upper, axis=(0, 1), keepdims=True)
    img_norm = (img_data - mins) / (maxs - mins + 1e-8)
    return np.clip(img_norm, 0, 1)

def save_geotif(path, data, profile):
    profile.update(dtype=rasterio.float32, count=data.shape[0], compress='lzw')
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(rasterio.float32))

def read_gt_img(path):
    """读取 GT 图像并返回 numpy"""
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)

def inference(args):
    # 1. 加载配置
    cfg = load_config(args.config)
    
    # 2. 确定 Checkpoint 路径 
    raw_ckpt_path = args.checkpoint if args.checkpoint else cfg.inference.checkpoint_path
    ckpt_path = Path(raw_ckpt_path).resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"❌ Checkpoint not found: {ckpt_path}")

    # 3. 输出目录构建
    if ckpt_path.parent.name == "checkpoints":
        exp_root = ckpt_path.parent.parent
    else:
        exp_root = ckpt_path.parent

    current_time = datetime.now().strftime("%H%M%S")
    folder_name = f"inference_{ckpt_path.stem}_{current_time}"
    
    out_root = exp_root / folder_name
    vis_dir = out_root / "vis"
    tif_dir = out_root / "tif"

    out_root.mkdir(parents=True, exist_ok=True)

    if cfg.inference.save_vis: vis_dir.mkdir(parents=True, exist_ok=True)
    if cfg.inference.save_tif: tif_dir.mkdir(parents=True, exist_ok=True)
    
    save_config(cfg, out_root / "inference_config.yaml")
    
    print(f"🚀 Inference Project: {cfg.project_name}")
    print(f"📂 Saving results to: {out_root}")

    # 4. 模型初始化
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualEncoderUNetFusion(
        pan_ch=cfg.model.pan_ch, ms_ch=cfg.model.ms_ch, out_ch=cfg.model.out_ch
    ).to(device)

    print(f"🔄 Loading weights: {ckpt_path.name}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    model.load_state_dict(state_dict)
    model.eval()

    # 5. 数据准备
    src_dir = Path(cfg.inference.input_dir)
    pan_files = sorted(list(src_dir.glob("*_pan.tif")))
    
    if not pan_files:
        print(f"❌ No data found in {src_dir}")
        return

    # [新增] 评估相关初始化
    eval_active = getattr(cfg.evaluation, 'active', False)
    eval_mode = getattr(cfg.evaluation, 'mode', 'reduced')
    eval_results = [] # 存储每张图的指标
    
    if eval_active:
        print(f"📊 Evaluation Enabled. Mode: {eval_mode}")

    # 6. 推理循环
    fixed_max = float(cfg.data.fixed_max)
    
    for pan_path in tqdm(pan_files, desc="Inferencing"):
        base_name = pan_path.name.replace("_pan.tif", "")
        ms_path = pan_path.parent / f"{base_name}_mul.tif"

        if not ms_path.exists(): continue

        # --- A. 读取与预处理 ---
        with rasterio.open(pan_path) as src:
            pan_raw = src.read().astype(np.float32) # [1, H, W]
            profile = src.profile
        with rasterio.open(ms_path) as src:
            ms_raw = src.read().astype(np.float32)  # [C, H, W]

        # 归一化 & Tensor
        pan_t = torch.from_numpy(pan_raw / fixed_max).unsqueeze(0).to(device)
        ms_t  = torch.from_numpy(ms_raw / fixed_max).unsqueeze(0).to(device)

        # 裁剪对齐 (16倍数)
        _, _, h, w = pan_t.shape
        h_crop, w_crop = (h // 16) * 16, (w // 16) * 16
        if h_crop == 0 or w_crop == 0: continue

        pan_t = pan_t[:, :, :h_crop, :w_crop]
        ms_t  = ms_t[:, :, :h_crop, :w_crop]

        # --- B. 前向推理 ---
        with torch.no_grad():
            pred_t = model(pan_t, ms_t)

        # --- C. 后处理 ---
        pred_np = pred_t.squeeze(0).cpu().numpy() # [C, H_crop, W_crop]
        if cfg.inference.restore_amplitude:
            pred_np = pred_np * fixed_max

        # --- D. [核心新增] 质量评价 ---
        if eval_active:
            metrics = {"ID": base_name}
            
            # 准备数据: 转为 (H, W, C) 格式用于 metric 计算
            fused_eval = pred_np.transpose(1, 2, 0)
            
            # 1. 有参考评价 (Reduced / Reference-based)
            if eval_mode in ['reduced', 'both']:
                # 寻找 GT: M1-0_ymul.tif
                gt_name = f"{base_name}_ymul.tif"
                gt_path = Path(cfg.evaluation.gt_dir) / gt_name
                
                if gt_path.exists():
                    gt_raw = read_gt_img(gt_path) # [C, H, W]
                    # 裁剪 GT 以匹配预测结果尺寸
                    gt_crop = gt_raw[:, :h_crop, :w_crop].transpose(1, 2, 0)
                    
                    # 计算指标
                    # 注意: 这里最好不用 fixed_max 归一化，保持原始物理数值计算，或者统一归一化
                    # ERGAS 需要原始数值计算才有意义
                    metrics['CC']    = calc_cc(fused_eval, gt_crop)
                    metrics['SAM']   = calc_sam(fused_eval, gt_crop)
                    metrics['ERGAS'] = calc_ergas(fused_eval, gt_crop, scale=4)
                    metrics['SSIM']  = calc_ssim(fused_eval, gt_crop)
                    # 你可以在这里加 PSNR: metrics['PSNR'] = calc_psnr(fused_eval, gt_crop, data_range=fixed_max)
                else:
                    print(f"⚠️ GT missing for {base_name}, skipping reduced metrics.")

            # 2. 无参考评价 (Full / No-Reference)
            if eval_mode in ['full', 'both']:
                # 准备原始输入 (需要转置为 H,W,C 并裁剪)
                pan_eval = pan_raw[0, :h_crop, :w_crop] # [H, W] (如果是3维需要加axis)
                if pan_eval.ndim == 2: pan_eval = pan_eval[:, :, np.newaxis]
                
                ms_eval = ms_raw[:, :h_crop, :w_crop].transpose(1, 2, 0) # [H, W, C]
                
                # 计算 QNR 体系
                qnr, dl, ds = calc_qnr(fused_eval, pan_eval, ms_eval, scale=4)
                metrics['QNR'] = qnr
                metrics['D_lambda'] = dl
                metrics['D_s'] = ds

            eval_results.append(metrics)

        # --- E. 保存结果 ---
        # 保存 TIF
        if cfg.inference.save_tif:
            profile.update(height=h_crop, width=w_crop)
            save_geotif(tif_dir / f"{base_name}_fused.tif", pred_np, profile)

        # 保存可视化
        if cfg.inference.save_vis:
            rgb = cfg.inference.rgb_bands
            if max(rgb) >= ms_raw.shape[0]: rgb = [0, 1, 2]
            
            v_pan = normalize_percentile(pan_raw[0, :h_crop, :w_crop])
            v_ms  = normalize_percentile(ms_raw[rgb, :h_crop, :w_crop].transpose(1, 2, 0))
            v_pred = normalize_percentile(pred_np[rgb, :, :].transpose(1, 2, 0))
            
            fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
            ax[0].imshow(v_pan, cmap='gray'); ax[0].set_title("PAN")
            ax[1].imshow(v_ms); ax[1].set_title("MS")
            ax[2].imshow(v_pred); ax[2].set_title("Fused")
            for a in ax: a.axis('off')
            plt.tight_layout()
            plt.savefig(vis_dir / f"{base_name}_vis_combined.png", dpi=100)
            plt.close()
            
            # 保存单图
            plt.imsave(vis_dir / f"{base_name}_vis_pan.png", v_pan, cmap='gray')
            plt.imsave(vis_dir / f"{base_name}_vis_ms.png", v_ms)
            plt.imsave(vis_dir / f"{base_name}_vis_fused.png", v_pred)

    # --- F. 保存评估报告 ---
    if eval_active and eval_results:
        df = pd.DataFrame(eval_results)
        
        # 计算平均值并添加到底部
        mean_val = df.mean(numeric_only=True)
        mean_df = pd.DataFrame(mean_val).T
        mean_df['ID'] = 'AVERAGE'
        df = pd.concat([df, mean_df], ignore_index=True)
        
        # 调整列顺序，把 ID 放前面
        cols = ['ID'] + [c for c in df.columns if c != 'ID']
        df = df[cols]
        
        csv_path = out_root / "metrics_report.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n📊 Evaluation Report saved to: {csv_path}")
        print("Average Metrics:")
        print(mean_val)

    print(f"\n✅ All Done! Output: {out_root}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/base.yaml", help="Config file path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Specific checkpoint path")
    args = parser.parse_args()
    inference(args)