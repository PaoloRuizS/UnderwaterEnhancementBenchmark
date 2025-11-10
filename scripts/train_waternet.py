# from scripts.dataset_waternet import WaterNetDataset

# ds = WaterNetDataset("data/processed/MIXED_512/train/input")
# print("✅ Total imágenes encontradas:", len(ds))


import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
import numpy as np

from models.waternet import WaterNet
from scripts.dataset_waternet import WaterNetDataset


# ---------------- CONFIG ----------------
# ---------------- CONFIG ----------------
CFG = {
    "train_dir": "data/processed/MIXED_512/train/input",
    "out_dir": "outputs/waternet_mixed_512",
    "batch_size": 1,
    "img_size": 512,
    "num_epochs": 45,
    "lr": 1e-4,
    "patience": 10,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

os.makedirs(CFG["out_dir"], exist_ok=True)
os.makedirs(os.path.join(CFG["out_dir"], "ckpts"), exist_ok=True)
os.makedirs(os.path.join(CFG["out_dir"], "samples"), exist_ok=True)


# ---------------- LOSSES ----------------
class VGGLoss(nn.Module):
    """Perceptual loss con VGG19."""
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg19, VGG19_Weights
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features[:16]
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.eval().to(CFG["device"])

    def forward(self, x, y):
        return torch.mean(torch.abs(self.vgg(x) - self.vgg(y)))


# ---------------- DATA ----------------
def get_loader(path, batch_size, shuffle=True):
    dataset = WaterNetDataset(path)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)



train_loader = get_loader(CFG["train_dir"], CFG["batch_size"], True)


# ---------------- TRAIN ----------------
def main():
    from models.waternet import WaterNet  # asegúrate que existe este modelo
    from scripts.dataset_waternet import WaterNetDataset
    import torch.nn as nn
    import torch.optim as optim
    from tqdm import tqdm
    from torchvision.utils import save_image
    import os

    device = torch.device(CFG["device"])
    print(f"🚀 Entrenando WaterNet en {device} (auto-supervisado, img_size={CFG['img_size']})")

    # Cargar dataset y modelo
    train_loader = get_loader(CFG["train_dir"], CFG["batch_size"], True)
    model = WaterNet(in_channels=15).to(device)  # asegúrate de usar 15 canales
    optimizer = optim.Adam(model.parameters(), lr=CFG["lr"])
    loss_fn = nn.L1Loss()  # pérdida básica de reconstrucción (auto-supervisada)

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, CFG["num_epochs"] + 1):
        model.train()
        running_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{CFG['num_epochs']}")
        for batch in pbar:
            inp = batch["input"].to(device)

            # Forward: el modelo genera salida mejorada
            out = model(inp)

            # Auto-supervisado → reconstruir la imagen original (proxy)
            inp_rgb = inp[:, 0:3, :, :]
            loss = loss_fn(out, inp_rgb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = running_loss / len(train_loader)
        print(f"📊 Epoch {epoch}: loss={avg_loss:.4f}")

        # Guardar muestras visuales
        if epoch % 10 == 0:
            with torch.no_grad():
                sample = next(iter(train_loader))["input"].to(device)
                pred = torch.clamp(model(sample), 0, 1)
                save_image(pred[:3], os.path.join(CFG["out_dir"], f"sample_epoch_{epoch}.png"))

        # Early stopping
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            os.makedirs(os.path.join(CFG["out_dir"], "ckpts"), exist_ok=True)
            torch.save({"model": model.state_dict()}, os.path.join(CFG["out_dir"], "ckpts", "waternet_best.pt"))
            print(f"💾 Guardado mejor modelo (loss={avg_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= CFG["patience"]:
                print(f"⏹ Early stopping activado (sin mejora en {CFG['patience']} epochs).")
                break

    print("✅ Entrenamiento finalizado.")


if __name__ == "__main__":
    main()
