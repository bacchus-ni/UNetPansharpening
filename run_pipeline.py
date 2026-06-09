import os
import sys
import yaml
import subprocess
import glob
from pathlib import Path

def load_simple_config(config_path):
    """读取yaml"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def run_command(cmd):
    """执行Shell命令，并实时打印输出"""
    print(f"⚡ Executing: {cmd}")
    subprocess.check_call(cmd, shell=True)

def find_latest_experiment(output_root):
    """找到 output 目录下最新的时间戳文件夹"""
    all_subdirs = [d for d in glob.glob(os.path.join(output_root, "*")) if os.path.isdir(d)]
    
    if not all_subdirs:
        return None
    
    # 按修改时间排序
    latest_dir = max(all_subdirs, key=os.path.getmtime)
    return latest_dir

def main():
    # ================= 配置区域 =================
    CONFIG_PATH = "configs/base.yaml"
    PYTHON_EXE = sys.executable # 获取当前环境的 python 解释器路径
    # ===========================================

    print("========================================================")
    print("🚀 Auto Pipeline: Train -> Locate Checkpoint -> Inference")
    print("========================================================")

    # 1. 读取配置
    if not os.path.exists(CONFIG_PATH):
        print(f"❌ Config not found: {CONFIG_PATH}")
        return

    cfg = load_simple_config(CONFIG_PATH)
    
    # 获取关键参数
    output_root = cfg.get('output_root', './output')
    epochs = cfg['train']['epochs']
    
    # 2. 执行训练
    print("\n[Step 1/3] Starting Training...")
    try:
        run_command(f"{PYTHON_EXE} src/train.py --config {CONFIG_PATH}")
    except subprocess.CalledProcessError:
        print("❌ Training failed. Pipeline aborted.")
        return

    # 3. 定位结果
    print("\n[Step 2/3] Locating Training Output...")
    latest_exp_dir = find_latest_experiment(output_root)
    
    if not latest_exp_dir:
        print(f"❌ No output folder found in {output_root}")
        return

    print(f"✅ Found latest experiment: {latest_exp_dir}")

    # 构建最终模型的路径
    ckpt_path = os.path.join(latest_exp_dir, "checkpoints", f"model_ep{epochs}.pth")
    
    if not os.path.exists(ckpt_path):
        print(f"❌ Expected checkpoint not found: {ckpt_path}")
        print("   Did training finish successfully?")
        return
    
    print(f"✅ Target Checkpoint: {ckpt_path}")

    # 4. 执行推理 
    print("\n[Step 3/3] Starting Inference...")
    try:
        # 通过 --checkpoint 参数覆盖 config.yaml 里的默认路径
        cmd = f"{PYTHON_EXE} src/inference.py --config {CONFIG_PATH} --checkpoint \"{ckpt_path}\""
        run_command(cmd)
    except subprocess.CalledProcessError:
        print("❌ Inference failed.")
        return

    print("\n========================================================")
    print("🎉 Pipeline Completed Successfully!")
    print(f"📂 Verify results in: {latest_exp_dir}")
    print("========================================================")

if __name__ == "__main__":
    main()