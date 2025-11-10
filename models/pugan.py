import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Bloque Residual ---
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


# --- Bloque Downsample ---
def down_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 4, 2, 1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True)
    )


# --- Bloque Upsample ---
def up_block(in_c, out_c):
    return nn.Sequential(
        nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True)
    )


# --- Generador PU-GAN ---
class GeneratorPUGAN(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()

        # Encoder
        self.down1 = down_block(in_channels, 64)
        self.down2 = down_block(64, 128)
        self.down3 = down_block(128, 256)
        self.down4 = down_block(256, 512)

        # Bottleneck con bloques residuales
        self.res_blocks = nn.Sequential(
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512)
        )

        # Decoder
        self.up1 = up_block(512, 256)
        self.up2 = up_block(512, 128)
        self.up3 = up_block(256, 64)
        self.up4 = nn.ConvTranspose2d(128, out_channels, 4, 2, 1)

        self.tanh = nn.Tanh()

    def forward(self, x):
        e1 = self.down1(x)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        e4 = self.down4(e3)

        b = self.res_blocks(e4)

        d1 = self.up1(b)
        d2 = self.up2(torch.cat([d1, e3], dim=1))
        d3 = self.up3(torch.cat([d2, e2], dim=1))
        d4 = self.up4(torch.cat([d3, e1], dim=1))

        return self.tanh(d4)
