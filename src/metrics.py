import numpy as np
import cv2
from skimage.metrics import structural_similarity as sk_ssim

# ==============================================================================
# 基础工具
# ==============================================================================
def to_float(img):
    """
    强制将图像转换为 float64 以避免计算溢出。
    这是解决指标计算错误的很多关键。
    """
    return img.astype(np.float64)

# ==============================================================================
# 有参考评价指标 (Reference-based / Reduced Resolution)
# 依据 PDF 第 93-100 页
# ==============================================================================

def calc_cc(img1, img2):
    """
    相关系数 (Correlation Coefficient, CC) - PDF P93/96
    理想值: 1.0
    """
    img1 = to_float(img1)
    img2 = to_float(img2)
    
    # 展平计算全局相关性
    v1 = img1.flatten()
    v2 = img2.flatten()
    
    # 避免方差为0的情况
    if v1.std() == 0 or v2.std() == 0:
        return 0
        
    return np.corrcoef(v1, v2)[0, 1]

def calc_ssim(img1, img2, data_range=None):
    """
    结构相似性 (SSIM) - PDF P97/100
    理想值: 1.0
    """
    # 这里的 data_range 很重要，如果不指定，skimage 会根据数据类型推断
    # 对于遥感数据，显式指定 max-min 更安全
    if data_range is None:
        data_range = max(img1.max(), img2.max()) - min(img1.min(), img2.min())
    
    c = img1.shape[2]
    ssims = []
    for i in range(c):
        ssims.append(sk_ssim(img1[..., i], img2[..., i], data_range=data_range))
    return np.mean(ssims)

def calc_sam(img1, img2):
    """
    光谱角映射 (SAM) - PDF P94/97
    理想值: 0
    单位: 角度 (Degree)
    """
    img1 = to_float(img1)
    img2 = to_float(img2)
    
    # 转换为向量形式 [N, C]
    h, w, c = img1.shape
    v1 = img1.reshape(-1, c)
    v2 = img2.reshape(-1, c)
    
    # 1. 计算点积 (A . B)
    numerator = np.sum(v1 * v2, axis=1)
    
    # 2. 计算模长 (|A| * |B|)
    norm1 = np.linalg.norm(v1, axis=1)
    norm2 = np.linalg.norm(v2, axis=1)
    denominator = norm1 * norm2
    
    # 3. 避免除以零
    # 只计算那些模长不为0的像素，模长为0的像素SAM设为0
    valid_mask = denominator > 1e-8
    
    sam_angles = np.zeros_like(numerator)
    
    # 计算余弦值并截断到 [-1, 1] 防止数值误差导致 NaN
    cos_theta = numerator[valid_mask] / denominator[valid_mask]
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    
    sam_angles[valid_mask] = np.arccos(cos_theta)
    
    # 转换为角度制
    sam_deg = np.mean(sam_angles) * (180 / np.pi)
    return sam_deg

def calc_ergas(img_fused, img_gt, scale=4):
    """
    全局相对光谱误差 (ERGAS) - PDF P95/98
    理想值: 0
    公式: 100 * (h/l) * sqrt( mean( (RMSE_i / Mean_i)^2 ) )
    """
    img_fused = to_float(img_fused)
    img_gt = to_float(img_gt)
    
    h, w, c = img_fused.shape
    
    sum_ergas = 0
    for i in range(c):
        # 计算 RMSE
        diff = img_fused[..., i] - img_gt[..., i]
        rmse = np.sqrt(np.mean(diff ** 2))
        
        # 计算 GT 均值
        mean_val = np.mean(img_gt[..., i])
        
        # 避免均值为0 (比如纯黑填充区域)
        if mean_val != 0:
            sum_ergas += (rmse / mean_val) ** 2
    
    ergas = 100 * (1 / scale) * np.sqrt(sum_ergas / c) # 注意 scale 定义，通常 r = H/L = 4
    # PDF 公式中 r = h/l (全色/多光谱分辨率比)，通常是 1/4 或者 4？
    # 按照公式 ERGAS = 100 * r * ... 如果 r 是 0.25 (GSD比)，那这里乘 0.25
    # 但通常表述为 "ratio of high/low resolution" 比如 4倍下采样，ratio=4。
    # 这里根据你的scale=4，如果GT是原图，Fused是融合图，分辨率比是4 (Fused/MS_LR)，
    # 但 ERGAS 经典实现里系数是 d_h / d_l，所以如果是 4 倍关系，系数是 1/4 (0.25) 还是 4?
    # 修正：ERGAS 经典公式系数是 (dh/dl)，即 像元尺寸之比。
    # Pan像元 2m，MS像元 8m。 dh/dl = 2/8 = 0.25。
    # 所以这里应该是 1/scale (如果scale=4代表4倍关系)。
    # 许多代码库写的是 scale，那是假设 scale 是 GSD_low / GSD_high。
    # 鉴于你的结果偏大，可能是这里乘了 4 而不是除以 4。
    # 根据 Wald 协议标准，系数是 GSD_pan / GSD_ms。
    
    return 100 * (1/scale) * np.sqrt(sum_ergas / c)

# ==============================================================================
# 无参考评价指标 (No-Reference / QNR Protocol)
# 依据 PDF 第 98-99, 101-102 页
# ==============================================================================

def q_index(img1, img2):
    """
    通用图像质量索引 (UIQI) - PDF P96/99
    QNR 的基础组件
    """
    img1 = to_float(img1.flatten())
    img2 = to_float(img2.flatten())
    
    mean1 = np.mean(img1)
    mean2 = np.mean(img2)
    
    std1 = np.std(img1)
    std2 = np.std(img2)
    
    # 协方差 (ddof=0 对应 numpy 的 std 计算方式)
    cov = np.mean((img1 - mean1) * (img2 - mean2))
    
    numerator = 4 * cov * mean1 * mean2
    denominator = (std1**2 + std2**2) * (mean1**2 + mean2**2)
    
    if denominator == 0:
        return 0
        
    return numerator / denominator

def calc_d_lambda(fused, ms_lr):
    """
    光谱失真 D_lambda - PDF P98/101
    理想值: 0
    比较波段间相关性的差异
    """
    h, w, c = fused.shape
    
    # 为了计算 Q-index，MS_LR 必须和 Fused 尺寸一致（插值到同一尺度）
    if ms_lr.shape[0] != h:
        ms_lr_interp = cv2.resize(ms_lr, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        ms_lr_interp = ms_lr

    d_lambda = 0
    for i in range(c):
        for j in range(c):
            if i != j:
                # Fused 波段间关系
                q_fused = q_index(fused[..., i], fused[..., j])
                # 原始 MS 波段间关系
                q_ms = q_index(ms_lr_interp[..., i], ms_lr_interp[..., j])
                
                d_lambda += np.abs(q_fused - q_ms)
    
    p = 1
    return (d_lambda / (c * (c - 1))) ** p

def calc_d_s(fused, pan, ms_lr, scale=4):
    """
    空间失真 D_s - PDF P99/102
    理想值: 0
    比较 (Fused vs PAN) 与 (MS vs Degraded_PAN) 的关系
    """
    h, w, c = fused.shape
    
    # 1. 制造降质 PAN (模拟低分尺度)
    # 使用 INTER_AREA 是模拟传感器积分的最佳降采样方式
    pan_lr = cv2.resize(pan, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    
    # 确保 ms_lr 是原始低分辨率尺寸
    if ms_lr.shape[0] != (h // scale):
        # 如果传入的 ms_lr 已经被上采样了，这里需要变回去
        ms_lr_real = cv2.resize(ms_lr, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    else:
        ms_lr_real = ms_lr

    d_s = 0
    for i in range(c):
        # 关系 A: 高分尺度 (Fused vs PAN)
        # 注意 PAN 通常是 (H,W) 或 (H,W,1)
        pan_band = pan if pan.ndim == 2 else pan[..., 0]
        q_high = q_index(fused[..., i], pan_band)
        
        # 关系 B: 低分尺度 (MS_LR vs PAN_LR)
        q_low = q_index(ms_lr_real[..., i], pan_lr)
        
        d_s += np.abs(q_high - q_low)
        
    q = 1
    return (d_s / c) ** q

def calc_qnr(fused, pan, ms_lr, scale=4):
    """
    QNR 综合指标 - PDF P99/102
    理想值: 1
    """
    dl = calc_d_lambda(fused, ms_lr)
    ds = calc_d_s(fused, pan, ms_lr, scale)
    
    qnr = (1 - dl) * (1 - ds)
    return qnr, dl, ds