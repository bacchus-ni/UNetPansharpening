import torch
from torch.utils.data import Dataset
from pathlib import Path
import rasterio
import numpy as np
import random

class PanSharpeningDataset(Dataset):
    def __init__(self, root_dir, mode='train', memory_cache=True, fixed_max=2047.0, augmentation=False):
        """
        参数:
            root_dir (str): 数据路径
            mode (str): 模式标记 ('train'/'val')
            memory_cache (bool): 是否加载到内存
            fixed_max (float): 归一化分母 (从 config 传入)
            augmentation (bool): 是否开启数据增强 (从 config 传入)
        """
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.memory_cache = memory_cache
        self.fixed_max = float(fixed_max)  # 接收配置中的固定归一化数值
        self.enable_aug = augmentation     # 接收配置中的增强开关
        
        # 寻找所有 _pan.tif 文件
        self.pan_files = sorted(list(self.root_dir.glob("*_pan.tif")))
        if len(self.pan_files) == 0:
            print(f"⚠️ Warning: 在 {root_dir} 未找到数据，请检查路径。")
            
        print(f"[{mode.upper()}] Found {len(self.pan_files)} images.")
        print(f"    - Normalization: Div by {self.fixed_max}")
        print(f"    - Augmentation: {self.enable_aug}")
        print(f"    - Cache to RAM: {self.memory_cache}")

        # 内存缓存
        self.cache = []
        if self.memory_cache:
            print("⏳ Caching data to RAM...")
            for f in self.pan_files:
                self.cache.append(self._load_file(f))
            print("✅ Cache finished.")

    def __len__(self):
        return len(self.pan_files)

    def _load_file(self, pan_path):
        """读取并预处理单对文件"""
        # 推断 MS 路径
        ms_path = pan_path.parent / pan_path.name.replace("_pan.tif", "_mul.tif")
        
        if not ms_path.exists():
             raise FileNotFoundError(f"MS file not found: {ms_path}")

        # 读取数据
        with rasterio.open(pan_path) as src:
            pan = src.read().astype(np.float32) # [1, H, W]
        with rasterio.open(ms_path) as src:
            ms = src.read().astype(np.float32)  # [C, H, W]

        # === 归一化 ===
        # 使用从 __init__ 传入的 self.fixed_max
        pan = pan / self.fixed_max
        ms  = ms  / self.fixed_max
        
        # 截断到 0-1 之间 (防止极少数坏点溢出)
        pan = np.clip(pan, 0, 1)
        ms  = np.clip(ms, 0, 1)

        return torch.from_numpy(pan), torch.from_numpy(ms)

    def _augment(self, pan, ms):
        """随机翻转与旋转"""
        # Horizontal Flip
        if random.random() > 0.5:
            pan = torch.flip(pan, dims=[2])
            ms = torch.flip(ms, dims=[2])
        
        # Vertical Flip
        if random.random() > 0.5:
            pan = torch.flip(pan, dims=[1])
            ms = torch.flip(ms, dims=[1])
            
        # Rotate 90/180/270
        k = random.randint(0, 3)
        if k > 0:
            pan = torch.rot90(pan, k, dims=[1, 2])
            ms = torch.rot90(ms, k, dims=[1, 2])
            
        return pan, ms

    def __getitem__(self, idx):
        if self.memory_cache:
            pan, ms = self.cache[idx]
        else:
            pan, ms = self._load_file(self.pan_files[idx])

        # 数据增强控制 
        if self.enable_aug:
            pan, ms = self._augment(pan, ms)

        return pan, ms