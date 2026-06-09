import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义拉普拉斯算子 (二阶微分，对细节极度敏感)
        kernel = [[0, -1, 0], 
                  [-1, 4, -1], 
                  [0, -1, 0]]
        
        k = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
        self.register_buffer('k', k)

    def gradient(self, x):
        # x: [B, 1, H, W]
        return F.conv2d(x, self.k, padding=1)

    def forward(self, pred, pan):
        # 1. 转为单通道强度
        pred_intensity = torch.mean(pred, dim=1, keepdim=True)
        
        # 2. 计算拉普拉斯特征
        grad_pred = self.gradient(pred_intensity)
        grad_pan  = self.gradient(pan)
        
        # 3. L1 Loss
        return F.l1_loss(grad_pred, grad_pan)
    
#  SAM 损失
class SAMLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        """
        x: Pred [B, C, H, W]
        y: Target [B, C, H, W]
        """
        # 1. 计算点积 (Dot Product) -> [B, H, W]
        dot_product = (x * y).sum(dim=1)
        
        # 2. 计算模长 (Norm) -> [B, H, W]
        norm_x = torch.norm(x, dim=1)
        norm_y = torch.norm(y, dim=1)
        
        # 3. 计算余弦相似度 (Cosine Similarity)
        # 加 eps 防止分母为 0
        denominator = norm_x * norm_y + 1e-8
        cos_theta = dot_product / denominator
        
        # 4. 截断 (Clip) 防止 acos 越界
        cos_theta = torch.clamp(cos_theta, -1 + 1e-7, 1 - 1e-7)
        
        # 5. 计算角度 (SAM)
        sam = torch.acos(cos_theta)
        
        # 6. 返回平均角度 (弧度制)
        return sam.mean()
    
class SSLLoss(nn.Module):
    def __init__(self, lambda_spat=0.5, lambda_sam=1.0):
        super().__init__()
        self.lambda_spat = lambda_spat
        self.lambda_sam = lambda_sam
        
        self.l1 = nn.L1Loss()
        self.spatial_crit = SpatialConsistencyLoss()
        self.sam_crit = SAMLoss()

    def forward(self, pred, pan, ms_input):
        # === 1. 光谱损失 ===
        scale_factor = 4 
        
        # 下采样 Pred
        pred_down = F.adaptive_avg_pool2d(pred, (pan.shape[2]//scale_factor, pan.shape[3]//scale_factor))
        
        # 下采样 MS
        # ms_input 是 [B, 8, 32, 32] (大图)，把它变成 [8, 8] (小图)
        ms_down = F.adaptive_avg_pool2d(ms_input, (pan.shape[2]//scale_factor, pan.shape[3]//scale_factor))
        
        loss_l1 = self.l1(pred_down, ms_down)
        loss_sam = self.sam_crit(pred_down, ms_down)

        # === 2. 空间损失  ===
        # Pred 的"强度纹理" 应该像 PAN
        loss_spat = self.spatial_crit(pred, pan)

        # === 3. 总损失 ===
        total_loss = loss_l1 + (self.lambda_sam * loss_sam) + (self.lambda_spat * loss_spat)
        
        return total_loss, loss_l1, loss_spat