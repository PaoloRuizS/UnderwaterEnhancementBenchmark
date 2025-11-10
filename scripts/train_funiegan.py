# scripts/train_funiegan.py
import os
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from tqdm import tqdm
import torchvision.models as models
from torchvision import transforms

# Ejecutar desde raíz: python -m scripts.train_funiegan
from scripts.dataset_loader import get_dataloaders
from models.funie_gan import GeneratorUNet, Discriminator


# ---------------- CONFIG ----------------
CFG = {
    "dataset": "MIXED",          # Dataset procesado (UIEB, EUVP o MIXED)
    "img_size": 256,             # Mantener 256, ya están redimensionadas
    "batch_size": 8,
    "num_workers": 0,
    "epochs": 50,
    "lr": 2e-4,
    "beta1": 0.5,
    "beta2": 0.999,
    "out_dir": "outputs/funie_gan_mixed_vgg19_256",
    "save_every": 1,
    "sample_every": 100,
    "amp": True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "patience": 12,
    "min_delta": 1e-4,
    "resume": None,
}

# ---------------- UTILS ----------------
def seed_all(seed: int = 42):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def to_minus1_1(x): return x * 2 - 1
def to_0_1(x): return (x + 1) / 2

def make_dirs():
    out = Path(CFG["out_dir"])
    (out / "ckpts").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    return out

def save_sample(input_b, fake_b, real_b, out_dir, tag):
    grid = torch.cat([to_0_1(input_b), to_0_1(fake_b), to_0_1(real_b)], dim=0)
    save_image(grid, out_dir / "samples" / f"{tag}.png", nrow=input_b.size(0))

def gan_targets_like(pred, real=True):
    return torch.ones_like(pred) if real else torch.zeros_like(pred)

def find_latest_ckpt(ckpt_dir: Path) -> Path | None:
    pattern = re.compile(r"funie_ep(\d+)\.pt$")
    best_n, best_path = -1, None
    for p in ckpt_dir.glob("funie_ep*.pt"):
        m = pattern.search(p.name)
        if m:
            n = int(m.group(1))
            if n > best_n:
                best_n, best_path = n, p
    return best_path

# ---------------- VGG19 Perceptual Loss ----------------
class VGG19PerceptualLoss(nn.Module):
    def __init__(self, resize=False):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.resize = resize
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    def forward(self, x, y):
        # Convertir de [-1,1] a [0,1]
        x = (x + 1) / 2
        y = (y + 1) / 2
        x = self.normalize(x)
        y = self.normalize(y)
        if self.resize:
            x = nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            y = nn.functional.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)
        feat_x = self.vgg(x)
        feat_y = self.vgg(y)
        return nn.functional.l1_loss(feat_x, feat_y)


# ---------------- MAIN ----------------
def main():
    seed_all(42)
    out_dir = make_dirs()
    device = torch.device(CFG["device"])

    loaders = get_dataloaders(
        CFG["dataset"],
        batch_size=CFG["batch_size"],
        num_workers=CFG["num_workers"],
        img_size=CFG["img_size"],
        normalize="none",
        pin_memory=True
    )

    train_loader = loaders.get("train")
    val_loader = loaders.get("val")
    print("Splits disponibles:", list(loaders.keys()))
    print(f"Batches por epoch (train): {len(train_loader)}")
    if val_loader: print(f"Batches por epoch (val):   {len(val_loader)}")

    netG = GeneratorUNet().to(device)
    netD = Discriminator().to(device)

    optG = optim.Adam(netG.parameters(), lr=CFG["lr"], betas=(CFG["beta1"], CFG["beta2"]))
    optD = optim.Adam(netD.parameters(), lr=CFG["lr"], betas=(CFG["beta1"], CFG["beta2"]))

    adv_criterion = nn.MSELoss()
    l1_criterion  = nn.L1Loss()
    vgg_loss      = VGG19PerceptualLoss().to(device)

    lambda_l1  = 7.0
    lambda_vgg = 3.0

    scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"])

    best_val = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, CFG["epochs"] + 1):
        netG.train(); netD.train()
        t0 = time.time()

        pbar = tqdm(train_loader, total=len(train_loader),
                    desc=f"Epoch {epoch}/{CFG['epochs']}", leave=True, ncols=100)

        for batch in pbar:
            inp = batch["input"].to(device)
            tgt = batch["target"].to(device)
            inp_n, tgt_n = to_minus1_1(inp), to_minus1_1(tgt)

            # --- Train Discriminator ---
            optD.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=CFG["amp"]):
                fake = netG(inp_n).detach()
                pred_real = netD(inp_n, tgt_n)
                pred_fake = netD(inp_n, fake)
                loss_d = 0.5 * (
                    adv_criterion(pred_real, gan_targets_like(pred_real, True)) +
                    adv_criterion(pred_fake, gan_targets_like(pred_fake, False))
                )
            scaler.scale(loss_d).backward()
            scaler.step(optD)

            # --- Train Generator ---
            optG.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=CFG["amp"]):
                fake = netG(inp_n)
                pred_fake = netD(inp_n, fake)
                loss_g_adv = adv_criterion(pred_fake, gan_targets_like(pred_fake, True))
                loss_g_l1  = l1_criterion(fake, tgt_n) * lambda_l1
                loss_g_vgg = vgg_loss(fake, tgt_n) * lambda_vgg
                loss_g = loss_g_adv + loss_g_l1 + loss_g_vgg
            scaler.scale(loss_g).backward()
            scaler.step(optG)
            scaler.update()

            pbar.set_postfix({
                "lossD": f"{loss_d.item():.3f}",
                "lossG": f"{loss_g.item():.3f}"
            }, refresh=False)

        # --------- Validación ---------
        val_l1 = None
        if val_loader:
            netG.eval()
            acc, n = 0.0, 0
            with torch.no_grad():
                for vb in val_loader:
                    vi = to_minus1_1(vb["input"].to(device))
                    vt = to_minus1_1(vb["target"].to(device))
                    vf = netG(vi)
                    acc += l1_criterion(vf, vt).item()
                    n += 1
            val_l1 = acc / max(n, 1)

        # --------- Early Stopping ---------
        msg = f"[Epoch {epoch}/{CFG['epochs']}] {time.time()-t0:.1f}s | lossD {loss_d.item():.3f} | lossG {loss_g.item():.3f}"
        if val_l1 is not None:
            msg += f" | val_L1 {val_l1:.3f}"
            if val_l1 + CFG["min_delta"] < best_val:
                best_val = val_l1
                epochs_no_improve = 0
                torch.save(netG.state_dict(), out_dir / "ckpts" / "funie_best.pt")
                msg += " | ✅ new best"
            else:
                epochs_no_improve += 1
                msg += f" | patience {epochs_no_improve}/{CFG['patience']}"
        print(msg)

        if val_l1 is not None and epochs_no_improve >= CFG["patience"]:
            print(f"\n🛑 Early stopping: sin mejora en {CFG['patience']} epochs. Mejor val_L1 = {best_val:.4f}")
            break

    print("✔ Entrenamiento completado. Modelos guardados en:", out_dir / "ckpts")


if __name__ == "__main__":
    main()
