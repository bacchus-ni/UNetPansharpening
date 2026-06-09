import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime

from model import DualEncoderUNetFusion
from dataset import PanSharpeningDataset
from loss import SSLLoss
from config import load_config, save_config

def main():
    # 1. 加载配置
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/base.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # 2. 实验目录设置
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_{cfg.experiment_desc.strip()}"
    exp_dir = os.path.join(cfg.output_root, run_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    save_config(cfg, os.path.join(exp_dir, "config.yaml"))

    # 设置设备
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cfg.train.gpu_ids))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    
    print(f"🚀 Run: {run_name} | GPUs: {num_gpus} | Verbose: {cfg.train.verbose}")

    # 3. 数据准备
    train_set = PanSharpeningDataset(
        root_dir=cfg.data.train_dir, 
        mode='train', 
        memory_cache=cfg.data.memory_cache,
        fixed_max=cfg.data.fixed_max,
        augmentation=cfg.data.augmentation.enable
    )
    
    total_batch_size = cfg.train.batch_size * max(1, num_gpus)
    train_loader = DataLoader(
        train_set, 
        batch_size=total_batch_size, 
        shuffle=True, 
        num_workers=cfg.data.num_workers, 
        pin_memory=cfg.data.pin_memory,
        drop_last=True
    )

    # 4. 模型初始化
    model = DualEncoderUNetFusion(
        pan_ch=cfg.model.pan_ch, 
        ms_ch=cfg.model.ms_ch, 
        out_ch=cfg.model.out_ch
    ).to(device)
    
    if cfg.model.resume_path:
        checkpoint = torch.load(cfg.model.resume_path, map_location=device)
        state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        model.load_state_dict(state_dict)

    if num_gpus > 1:
        model = nn.DataParallel(model)

    # 5. Loss & Optimizer
    criterion = SSLLoss(lambda_spat=cfg.loss.weights.lambda_spat).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    
    scheduler = None
    if cfg.train.scheduler.type == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.train.scheduler.step_size, gamma=cfg.train.scheduler.gamma)

    # 6. 训练循环
    print(f"🔥 Start training for {cfg.train.epochs} epochs...")
    
    # 获取 verbose 开关 
    is_verbose = getattr(cfg.train, 'verbose', True)

    for epoch in range(cfg.train.epochs):
        model.train()
        avg_loss = 0.0
        avg_spec = 0.0
        avg_spat = 0.0

        loader_iter = tqdm(
            train_loader, 
            desc=f"Ep [{epoch+1}/{cfg.train.epochs}]",
            disable=not is_verbose  
        )
        
        for pan, ms in loader_iter:
            pan, ms = pan.to(device), ms.to(device)

            pred = model(pan, ms)
            loss, l_spec, l_spat = criterion(pred, pan, ms)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 累加 Loss
            avg_loss += loss.item()
            avg_spec += l_spec.item()
            avg_spat += l_spat.item()
            
            # 只有在开启详细模式时，才更新进度条后缀
            if is_verbose:
                loader_iter.set_postfix(Loss=f"{loss.item():.4f}")

        if scheduler: scheduler.step()

        # 计算 Epoch 平均值
        n = len(train_loader)
        ep_loss = avg_loss / n
        ep_spec = avg_spec / n
        ep_spat = avg_spat / n

        # === 打印 Epoch 总结 ===
        if (epoch + 1) % 50 == 0:
            print(f"✅ Ep {epoch+1}: Total={ep_loss:.5f} | Spec={ep_spec:.5f} | Spat={ep_spat:.5f}")

        # 保存模型
        if (epoch + 1) % 50 == 0 or (epoch + 1) == cfg.train.epochs:
            save_path = os.path.join(ckpt_dir, f"model_ep{epoch+1}.pth")
            state_dict = model.module.state_dict() if num_gpus > 1 else model.state_dict()
            torch.save(state_dict, save_path)
            if is_verbose:
                print(f"💾 Saved: {save_path}")

    print(f"🎉 All Done! Output: {exp_dir}")

if __name__ == "__main__":
    main()