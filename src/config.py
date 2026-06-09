import yaml
import os

class DictObj:
    """
    将字典转换为对象
    """
    def __init__(self, data):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, DictObj(value))
            else:
                setattr(self, key, value)
    
    def __repr__(self):
        return str(self.__dict__)

def load_config(config_path):
    """
    读取 YAML 并返回配置对象
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件未找到: {config_path}")
        
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
        
    return DictObj(config_dict)

def save_config(config_obj, save_path):
    """
    保存当前配置到文件
    """
    def obj_to_dict(obj):
        if not hasattr(obj, '__dict__'):
            return obj
        result = {}
        for key, val in obj.__dict__.items():
            if isinstance(val, DictObj):
                result[key] = obj_to_dict(val)
            else:
                result[key] = val
        return result

    data = obj_to_dict(config_obj)
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

if __name__ == "__main__":
    cfg = load_config("./configs/base.yaml")
    print(f"Project: {cfg.project_name}")
    print(f"Batch Size: {cfg.train.batch_size}")
    print(f"RGB Bands: {cfg.inference.rgb_bands}")