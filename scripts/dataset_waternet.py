import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class WaterNetDataset(Dataset):
    """
    Dataset para WaterNet (auto-supervisado, sin pares).
    Genera múltiples versiones de la misma imagen (WB, GC, HE, Dehaze)
    y las concatena junto a la original → tensor de 15 canales.
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.img_files = [
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        self.transform = transform or transforms.ToTensor()

        if len(self.img_files) == 0:
            raise RuntimeError(f"No se encontraron imágenes en {root_dir}")

        #print(f"✅ Total imágenes encontradas: {len(self.img_files)}")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"No se pudo leer la imagen {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (512, 512)).astype(np.float32) / 255.0

        # --- Generar variantes ---
        img_wb = self.white_balance(img)
        img_gc = self.gamma_correction(img, gamma=1.5)
        img_he = self.histogram_equalization(img)
        img_dehaze = self.dehaze_simple(img)

        # --- Concatenar todas las versiones (5 imágenes × 3 canales = 15 canales) ---
        merged = np.concatenate([img, img_wb, img_gc, img_he, img_dehaze], axis=2)
        merged = np.clip(merged, 0, 1).astype(np.float32)

        # Convertir a tensor directamente (sin PIL)
        merged = torch.from_numpy(merged.transpose((2, 0, 1)))  # [15, H, W]

        return {"input": merged}

    # ------------------------------
    #  Métodos de preprocesamiento
    # ------------------------------

    def white_balance(self, img):
        """Balance de blancos aproximado (LAB)"""
        img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)

        avg_a = np.mean(lab[:, :, 1])
        avg_b = np.mean(lab[:, :, 2])

        lab[:, :, 1] -= ((avg_a - 128) * (lab[:, :, 0] / 255.0) * 1.1)
        lab[:, :, 2] -= ((avg_b - 128) * (lab[:, :, 0] / 255.0) * 1.1)

        lab = np.clip(lab, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return result.astype(np.float32) / 255.0

    def gamma_correction(self, img, gamma=1.5):
        """Corrección gamma"""
        return np.power(img, 1.0 / gamma)

    def histogram_equalization(self, img):
        """Equalización de histograma por canal"""
        img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        channels = cv2.split(img_uint8)
        eq_channels = [cv2.equalizeHist(c) for c in channels]
        eq_img = cv2.merge(eq_channels)
        return eq_img.astype(np.float32) / 255.0

    def dehaze_simple(self, img, t_min=0.1, w=0.95):
        """Desempañado básico por canal de oscuridad"""
        img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        dark = np.min(img_uint8, axis=2)
        A = np.max(dark)
        transmission = 1 - w * (dark / A)
        transmission = np.clip(transmission, t_min, 1)
        transmission = np.expand_dims(transmission, axis=2)

        J = (img_uint8 - (1 - transmission) * A) / transmission
        J = np.clip(J, 0, 255).astype(np.uint8)
        return J.astype(np.float32) / 255.0
