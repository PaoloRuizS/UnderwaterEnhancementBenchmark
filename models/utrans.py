import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Bloques básicos ----------

class ConvBlock(nn.Module):
    """Bloque convolucional simple."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=1),
            nn.ReLU(inplace=True)
        ]
        if norm:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SelfAttention(nn.Module):
    """Autoatención simplificada para feature maps."""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Conv2d(dim, dim // 8, 1)
        self.key = nn.Conv2d(dim, dim // 8, 1)
        self.value = nn.Conv2d(dim, dim, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(B, -1, H * W)
        attn = torch.bmm(q, k)
        attn = F.softmax(attn, dim=-1)
        v = self.value(x).view(B, -1, H * W)
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(B, C, H, W)
        return self.gamma * out + x


class TransformerBlock(nn.Module):
    """Bloque Transformer ligero."""
    def __init__(self, dim):
        super().__init__()
        self.attn = SelfAttention(dim)
        self.ff = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim * 4, dim, 1)
        )
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


# ---------- U-Trans Generator ----------

class UTransNet(nn.Module):
    """U-Net + Transformer para realce subacuático."""
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(in_channels, 64, norm=False)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)

        # Bottleneck transformer
        self.trans = TransformerBlock(512)

        # Decoder
        self.dec4 = ConvBlock(512 + 256, 256)
        self.dec3 = ConvBlock(256 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 64)
        self.out_conv = nn.Conv2d(64, out_channels, 1)

        # Upsampling
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))

        # Bottleneck
        t = self.trans(e4)

        # Decoder con skip connections
        d4 = self.dec4(torch.cat([self.up(t), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e1], dim=1))

        out = torch.sigmoid(self.out_conv(d2))
        return out
