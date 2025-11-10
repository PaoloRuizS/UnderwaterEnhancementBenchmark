import torch
import torch.nn as nn
import torch.nn.functional as F


# -------- Attention block --------
class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.query = nn.Conv2d(in_dim, in_dim // 8, 1)
        self.key = nn.Conv2d(in_dim, in_dim // 8, 1)
        self.value = nn.Conv2d(in_dim, in_dim, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)  # B x N x C'
        k = self.key(x).view(B, -1, H * W)                      # B x C' x N
        attn = self.softmax(torch.bmm(q, k))                    # B x N x N
        v = self.value(x).view(B, -1, H * W)                    # B x C x N

        out = torch.bmm(v, attn.permute(0, 2, 1))               # B x C x N
        out = out.view(B, C, H, W)
        return self.gamma * out + x


# -------- Encoder/Decoder blocks --------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_c, out_c, 4, 2, 1)]
        if norm:
            layers.append(nn.BatchNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DeconvBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# -------- Generator --------
class GeneratorUcolor(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, 64, norm=False)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.enc5 = ConvBlock(512, 512)
        self.enc6 = ConvBlock(512, 512)
        self.enc7 = ConvBlock(512, 512)

        self.attn = SelfAttention(512)

        self.dec1 = DeconvBlock(512, 512, dropout=True)
        self.dec2 = DeconvBlock(1024, 512, dropout=True)
        self.dec3 = DeconvBlock(1024, 512, dropout=True)
        self.dec4 = DeconvBlock(1024, 256)
        self.dec5 = DeconvBlock(512, 128)
        self.dec6 = DeconvBlock(256, 64)
        self.dec7 = nn.ConvTranspose2d(128, out_channels, 4, 2, 1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)
        e7 = self.enc7(e6)

        a = self.attn(e7)

        d1 = self.dec1(a)
        d2 = self.dec2(torch.cat([d1, e6], 1))
        d3 = self.dec3(torch.cat([d2, e5], 1))
        d4 = self.dec4(torch.cat([d3, e4], 1))
        d5 = self.dec5(torch.cat([d4, e3], 1))
        d6 = self.dec6(torch.cat([d5, e2], 1))
        d7 = self.dec7(torch.cat([d6, e1], 1))
        return self.tanh(d7)


# -------- Discriminator --------
class DiscriminatorUcolor(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        def block(in_c, out_c, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, 2, 1)]
            if norm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels * 2, 64, norm=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.Conv2d(512, 1, 4, 1, 1)
        )

    def forward(self, img_A, img_B):
        x = torch.cat((img_A, img_B), 1)
        return self.model(x)
