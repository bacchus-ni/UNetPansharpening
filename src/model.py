import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(Conv => ReLU) * 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)

class FusionBlock(nn.Module):
    """融合 PAN 和 MS 的特征"""
    def __init__(self, pan_ch, ms_ch, out_ch):
        super().__init__()
        self.fuse = DoubleConv(pan_ch + ms_ch, out_ch)

    def forward(self, pan_feat, ms_feat):
        x = torch.cat([pan_feat, ms_feat], dim=1)
        return self.fuse(x)

class DualEncoderUNetFusion(nn.Module):
    def __init__(self, pan_ch=1, ms_ch=8, out_ch=8):
        super().__init__()

        # Encoder - PAN
        self.pan_enc1 = DoubleConv(pan_ch, 32)
        self.pan_enc2 = DoubleConv(32, 64)

        # Encoder - MS
        self.ms_enc1 = DoubleConv(ms_ch, 32)
        self.ms_enc2 = DoubleConv(32, 64)

        self.pool = nn.MaxPool2d(2)

        # Fusion 
        self.fuse1 = FusionBlock(32, 32, 32)
        self.fuse2 = FusionBlock(64, 64, 64)

        # Bottleneck
        self.bottleneck = DoubleConv(64, 128)

        # Decoder
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        # Output Head
        self.out_conv = nn.Conv2d(32, out_ch, 1)

    def forward(self, pan, ms):
        # 1. 保存输入的 MS 用于残差连接
        ms_skip = ms 

        # 2. Encoder
        p1 = self.pan_enc1(pan)
        m1 = self.ms_enc1(ms)
        f1 = self.fuse1(p1, m1)
        
        p2 = self.pan_enc2(self.pool(p1))
        m2 = self.ms_enc2(self.pool(m1))
        f2 = self.fuse2(p2, m2)

        # 3. Bottleneck
        b = self.bottleneck(self.pool(f2))

        # 4. Decoder
        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, f2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, f1], dim=1))

        # 5. 网络预测的是残差
        residual = self.out_conv(d1) 

        # 6. 最终输出 = 原始MS + 残差
        out = ms_skip + residual
        
        return out