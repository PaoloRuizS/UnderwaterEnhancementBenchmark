# models/funie_gan.py
import torch
import torch.nn as nn

# -------------------------
# Bloques básicos
# -------------------------
def conv_block(in_c, out_c, k=4, s=2, p=1, norm=True):
    layers = [nn.Conv2d(in_c, out_c, k, s, p, bias=not norm)]
    if norm:
        layers += [nn.BatchNorm2d(out_c)]
    layers += [nn.LeakyReLU(0.2, inplace=True)]
    return nn.Sequential(*layers)

def deconv_block(in_c, out_c, k=4, s=2, p=1, dropout=False):
    layers = [
        nn.ConvTranspose2d(in_c, out_c, k, s, p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    ]
    if dropout:
        layers += [nn.Dropout(0.5)]
    return nn.Sequential(*layers)

# -------------------------
# Generator (U-Net)
# -------------------------
class GeneratorUNet(nn.Module):
    """
    Entrada:  (B,3,256,256)  -> Salida: (B,3,256,256)
    """
    def __init__(self, in_c=3, out_c=3):
        super().__init__()
        # Encoder
        self.d1 = conv_block(in_c, 64, norm=False)     # 128
        self.d2 = conv_block(64, 128)                  # 64
        self.d3 = conv_block(128, 256)                 # 32
        self.d4 = conv_block(256, 512)                 # 16
        self.d5 = conv_block(512, 512)                 # 8
        self.d6 = conv_block(512, 512)                 # 4
        self.d7 = conv_block(512, 512)                 # 2
        self.d8 = conv_block(512, 512, norm=False)     # 1

        # Decoder (skip connections)
        self.u1 = deconv_block(512, 512, dropout=True)   # 2
        self.u2 = deconv_block(1024, 512, dropout=True)  # 4
        self.u3 = deconv_block(1024, 512, dropout=True)  # 8
        self.u4 = deconv_block(1024, 512)                # 16
        self.u5 = deconv_block(1024, 256)                # 32
        self.u6 = deconv_block(512, 128)                 # 64
        self.u7 = deconv_block(256, 64)                  # 128
        self.out_conv = nn.ConvTranspose2d(128, out_c, 4, 2, 1)  # 256
        self.tanh = nn.Tanh()

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)
        bottleneck = self.d8(d7)

        u1 = self.u1(bottleneck)
        u2 = self.u2(torch.cat([u1, d7], dim=1))
        u3 = self.u3(torch.cat([u2, d6], dim=1))
        u4 = self.u4(torch.cat([u3, d5], dim=1))
        u5 = self.u5(torch.cat([u4, d4], dim=1))
        u6 = self.u6(torch.cat([u5, d3], dim=1))
        u7 = self.u7(torch.cat([u6, d2], dim=1))
        out = self.out_conv(torch.cat([u7, d1], dim=1))
        return self.tanh(out)  # escala [-1,1]

# -------------------------
# Discriminator (PatchGAN 70x70)
# -------------------------
class Discriminator(nn.Module):
    """
    Toma (input, target) concatenados en canal: (B,6,256,256) -> mapa real/fake
    """
    def __init__(self, in_c=3):
        super().__init__()
        c = 64
        self.net = nn.Sequential(
            # no norm en la primera capa
            nn.Conv2d(in_c*2, c, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),   # 128
            nn.Conv2d(c, c*2, 4, 2, 1, bias=False), nn.BatchNorm2d(c*2), nn.LeakyReLU(0.2, inplace=True),  # 64
            nn.Conv2d(c*2, c*4, 4, 2, 1, bias=False), nn.BatchNorm2d(c*4), nn.LeakyReLU(0.2, inplace=True), # 32
            nn.Conv2d(c*4, c*8, 4, 1, 1, bias=False), nn.BatchNorm2d(c*8), nn.LeakyReLU(0.2, inplace=True), # 31
            nn.Conv2d(c*8, 1, 4, 1, 1)  # -> (B,1,30,30) aprox
        )

    def forward(self, x, y):
        # x: input degradado, y: imagen "objetivo" (real o generada)
        return self.net(torch.cat([x, y], dim=1))
