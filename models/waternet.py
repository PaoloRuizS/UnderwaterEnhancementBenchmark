import torch
import torch.nn as nn
import torch.nn.functional as F


class WaterNet(nn.Module):
    """
    Implementación simplificada de WaterNet para realce submarino.
    Entrada: tensor [B, 15, H, W]  (5 imágenes concatenadas)
    Salida:  tensor [B, 3, H, W]   (imagen fusionada)
    """

    def __init__(self, in_channels=15):
        super(WaterNet, self).__init__()

        # Bloques convolucionales básicos
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256)
        )

        # Bloque de decodificación
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128)
        )

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64)
        )

        # Capa de salida: 3 canales RGB
        self.output = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)

        # Decoder
        d1 = self.deconv1(x3)
        d2 = self.deconv2(d1 + x2)  # Skip connection

        out = self.output(d2 + x1)
        return out
