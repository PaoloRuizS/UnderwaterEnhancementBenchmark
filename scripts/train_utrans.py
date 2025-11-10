import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
import numpy as np

from models.utrans import UTransNet
from scripts.dataset_loader import UnderwaterDataset

# ---------------- CONFIG ----------------
CFG = {
    "train_dir": Path("data/processed/MIXED_512/train"),
    "val_dir": Path("data/processed/MIXED_512/val"),
    "out_dir": Path("outputs/utrans_mixed_512"),
    "batch_size": 4,
    "img_size": 512,
    "num_epochs": 90,
    "lr": 1e-4,
    "lambda_l1": 100.0,
    "lambda_vgg": 10.0,
    "patience": 10,
    "resume_best": False,  # ✅ Reanudar desde el mejor modelo
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

# Crear carpetas
(CFG["out_dir"] / "ckpts").mkdir(parents=True, exist_ok=True)
(CFG["out_dir"] / "samples").mkdir(parents=True, exist_ok=True)

# ---------------- DATA ----------------
def get_loader(path, batch_size, shuffle=True):
    dataset = UnderwaterDataset(
        path,
        transform=transforms.Compose([
            transforms.Resize((CFG["img_size"], CFG["img_size"])),
            transforms.ToTensor()
        ])
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)

train_loader = get_loader(CFG["train_dir"], CFG["batch_size"], True)
val_loader = get_loader(CFG["val_dir"], CFG["batch_size"], False)

# ---------------- LOSSES ----------------
class VGGLoss(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg19, VGG19_Weights
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features[:16]
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.eval().to(CFG["device"])

    def forward(self, x, y):
        return torch.mean(torch.abs(self.vgg(x) - self.vgg(y)))


# ---------------- VALIDATION ----------------
def validate(model, loader, l1_loss_fn, vgg_loss_fn):
    model.eval()
    val_l1, val_vgg = [], []
    with torch.no_grad():
        for batch in loader:
            inp = batch["input"].to(CFG["device"])
            tgt = batch["target"].to(CFG["device"])
            out = model(inp)
            val_l1.append(l1_loss_fn(out, tgt).item())
            val_vgg.append(vgg_loss_fn(out, tgt).item())
    model.train()
    return np.mean(val_l1), np.mean(val_vgg)


# ---------------- MAIN ----------------
def main():
    device = torch.device(CFG["device"])
    #print(f"🚀 Entrenando PU-GAN en {device} (img_size={CFG['img_size']})")

    netG = UTransNet().to(device)
    print(f"🚀 Entrenando U-Trans en {device} (img_size={CFG['img_size']})")
    optimizer = optim.Adam(netG.parameters(), lr=CFG["lr"], betas=(0.5, 0.999))
    l1_loss_fn = nn.L1Loss()
    vgg_loss_fn = VGGLoss()

    best_val_loss = float("inf")
    patience_counter = 0
    start_epoch = 1

    # ✅ Intentar cargar desde el mejor modelo (no el último)
    best_ckpt_path = CFG["out_dir"] / "ckpts" / "pugan_best.pt"
    if CFG["resume_best"] and best_ckpt_path.exists():
        checkpoint = torch.load(best_ckpt_path, map_location=device)
        if "netG" in checkpoint:
            netG.load_state_dict(checkpoint["netG"])
        else:
            netG.load_state_dict(checkpoint)
        print(f"🔄 Reanudando desde el mejor modelo guardado ({best_ckpt_path.as_posix()})")

    for epoch in range(start_epoch, CFG["num_epochs"] + 1):
        netG.train()
        epoch_l1, epoch_vgg = 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{CFG['num_epochs']}")
        for batch in pbar:
            inp = batch["input"].to(device)
            tgt = batch["target"].to(device)

            optimizer.zero_grad()
            out = netG(inp)

            loss_l1 = l1_loss_fn(out, tgt)
            loss_vgg = vgg_loss_fn(out, tgt)
            loss = CFG["lambda_l1"] * loss_l1 + CFG["lambda_vgg"] * loss_vgg

            loss.backward()
            optimizer.step()

            epoch_l1 += loss_l1.item()
            epoch_vgg += loss_vgg.item()

            pbar.set_postfix({
                "L1": f"{loss_l1.item():.4f}",
                "VGG": f"{loss_vgg.item():.4f}"
            })

        # --- Validación ---
        val_l1, val_vgg = validate(netG, val_loader, l1_loss_fn, vgg_loss_fn)
        val_loss = CFG["lambda_l1"] * val_l1 + CFG["lambda_vgg"] * val_vgg
        print(f"📊 Epoch {epoch}: val_L1={val_l1:.4f}, val_VGG={val_vgg:.4f}, total={val_loss:.4f}")

        # Guardar ejemplos visuales
        if epoch % 5 == 0 or epoch == CFG["num_epochs"]:
            netG.eval()
            with torch.no_grad():
                sample = next(iter(val_loader))
                inp = sample["input"].to(device)
                tgt = sample["target"].to(device)
                pred = torch.clamp(netG(inp), 0, 1)
                grid = torch.cat([inp.cpu(), pred.cpu(), tgt.cpu()], dim=0)
                save_image(grid, CFG["out_dir"] / "samples" / f"epoch_{epoch:03d}.png", nrow=3, normalize=True)
            netG.train()

        # Guardar checkpoints (best y latest)
        latest_ckpt_path = CFG["out_dir"] / "ckpts" / "pugan_latest.pt"
        torch.save({
            "epoch": epoch,
            "netG": netG.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter
        }, latest_ckpt_path)

        # Guardar mejor modelo
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({"netG": netG.state_dict()}, best_ckpt_path)
            print(f"💾 Guardado mejor modelo (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= CFG["patience"]:
                print(f"⏹ Early stopping activado (sin mejora en {CFG['patience']} epochs).")
                break

    print("✅ Entrenamiento finalizado.")


if __name__ == "__main__":
    main()
