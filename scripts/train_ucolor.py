import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torchvision.utils import save_image
from tqdm import tqdm
import pytorch_msssim

from models.ucolor import GeneratorUcolor, DiscriminatorUcolor
from scripts.dataset_loader import get_dataloaders


CFG = {
    "dataset": "MIXED_512",
    "img_size": 512,
    "batch_size": 4,
    "num_workers": 0,
    "epochs": 50,
    "lr": 2e-4,
    "beta1": 0.5,
    "beta2": 0.999,
    "lambda_l1": 10.0,
    "lambda_vgg": 1.0,
    "lambda_ssim": 1.0,
    "lambda_gan": 0.1,
    "amp": True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "out_dir": "outputs/ucolor",
    "patience": 8
}


# ---------- VGG perceptual ----------
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg

    def forward(self, x, y):
        with torch.cuda.amp.autocast(enabled=True):
            fx = self.vgg(x)
            fy = self.vgg(y)
        return torch.mean(torch.abs(fx - fy))



# ---------- Utils ----------
def to_minus1_1(x): return x * 2 - 1
def to_0_1(x): return (x + 1) / 2


# ---------- Train ----------
def main():
    device = torch.device(CFG["device"])
    os.makedirs(CFG["out_dir"], exist_ok=True)
    loaders = get_dataloaders(CFG["dataset"], batch_size=CFG["batch_size"], img_size=CFG["img_size"])

    train_loader = loaders.get("train")
    val_loader = loaders.get("val")

    G = GeneratorUcolor().to(device)
    D = DiscriminatorUcolor().to(device)
    optG = optim.Adam(G.parameters(), lr=CFG["lr"], betas=(CFG["beta1"], CFG["beta2"]))
    optD = optim.Adam(D.parameters(), lr=CFG["lr"], betas=(CFG["beta1"], CFG["beta2"]))

    adv_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    ssim_loss = pytorch_msssim.SSIM(data_range=2.0, size_average=True, channel=3)
    vgg_loss = VGGPerceptualLoss().to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"])

    best_val = float("inf")
    patience = 0

    for epoch in range(1, CFG["epochs"] + 1):
        G.train(); D.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{CFG['epochs']}", ncols=100)
        for batch in pbar:
            inp = to_minus1_1(batch["input"].to(device))
            tgt = to_minus1_1(batch["target"].to(device))

            # --- Train D ---
            optD.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=CFG["amp"]):
                fake = G(inp).detach()
                real_pred = D(inp, tgt)
                fake_pred = D(inp, fake)
                loss_D = 0.5 * (adv_loss(real_pred, torch.ones_like(real_pred)) +
                                adv_loss(fake_pred, torch.zeros_like(fake_pred)))
            scaler.scale(loss_D).backward()
            scaler.step(optD)

            # --- Train G ---
            optG.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=CFG["amp"]):
                fake = G(inp)
                pred_fake = D(inp, fake)
                L_adv = adv_loss(pred_fake, torch.ones_like(pred_fake))
                L_l1 = l1_loss(fake, tgt)
                L_vgg = vgg_loss(to_0_1(fake), to_0_1(tgt))
                L_ssim = 1 - ssim_loss(fake, tgt)
                L_G = (CFG["lambda_gan"] * L_adv +
                       CFG["lambda_l1"] * L_l1 +
                       CFG["lambda_vgg"] * L_vgg +
                       CFG["lambda_ssim"] * L_ssim)
            scaler.scale(L_G).backward()
            scaler.step(optG)
            scaler.update()

            pbar.set_postfix({"L_G": f"{L_G.item():.3f}", "L_D": f"{loss_D.item():.3f}"})

        # Validation
        G.eval()
        with torch.no_grad():
            total_l1 = 0
            for val_batch in val_loader:
                vi = to_minus1_1(val_batch["input"].to(device))
                vt = to_minus1_1(val_batch["target"].to(device))
                vf = G(vi)
                total_l1 += l1_loss(vf, vt).item()
            val_L1 = total_l1 / len(val_loader)

        print(f"[Epoch {epoch}] val_L1={val_L1:.4f}")

        if val_L1 < best_val:
            best_val = val_L1
            patience = 0
            torch.save(G.state_dict(), os.path.join(CFG["out_dir"], "ucolor_best.pt"))
            print("✅ New best model saved.")
        else:
            patience += 1
            print(f"Patience {patience}/{CFG['patience']}")
            if patience >= CFG["patience"]:
                print("⏹ Early stopping.")
                break

    print("✔ Entrenamiento finalizado.")

if __name__ == "__main__":
    main()
