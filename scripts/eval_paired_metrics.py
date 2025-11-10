import os
import csv
import shutil
from pathlib import Path
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from models.ucolor import GeneratorUcolor
from scripts.dataset_loader import UnderwaterDataset
from lpips import LPIPS
from skimage.metrics import peak_signal_noise_ratio as psnr_score, structural_similarity as ssim_score


# ---------------- CONFIG ----------------
CFG = {
    "dataset": "MIXED_512",  # dataset de test (EUVP, UIEB o MIXED)
    "base_dir": "data/processed/MIXED_512/test",
    "ckpt_path": "outputs/ucolor/ucolor_best.pt",
    "out_dir": "outputs/eval_ucolor_MIXED_Test_512",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size": 4,
    "img_size": 512,
    "balance_k": 400,  # máx. imágenes por subdataset
    "save_examples": True,
    "num_examples": 6,
}


# ---------------- MÉTRICAS ----------------
def compute_psnr(img1, img2):
    img1 = img1.detach().cpu().numpy()
    img2 = img2.detach().cpu().numpy()
    return psnr_score(img1, img2, data_range=1.0)


def compute_ssim(img1, img2):
    img1 = img1.permute(1, 2, 0).detach().cpu().numpy()
    img2 = img2.permute(1, 2, 0).detach().cpu().numpy()
    try:
        return ssim_score(img1, img2, data_range=1.0, channel_axis=-1)
    except TypeError:
        return ssim_score(img1, img2, data_range=1.0, multichannel=True)


# ---------------- EVALUACIÓN ----------------
@torch.no_grad()
def evaluate_dataset(dataset_dir, netG, lpips_loss, balance_k=None):
    """Evalúa un dataset con estructura /input y /target dentro de dataset_dir."""
    dataset = UnderwaterDataset(
        dataset_dir,
        transform=transforms.Compose([
            transforms.Resize((CFG["img_size"], CFG["img_size"])),
            transforms.ToTensor()
        ])
    )

    if balance_k:
        from torch.utils.data import Subset
        dataset = Subset(dataset, list(range(min(balance_k, len(dataset)))))

    loader = DataLoader(dataset, batch_size=CFG["batch_size"], shuffle=False)
    psnr_vals, ssim_vals, lpips_vals = [], [], []

    for batch in tqdm(loader, desc=f"Evaluando {os.path.basename(dataset_dir)}", ncols=100):
        inp = batch["input"].to(CFG["device"])
        tgt = batch["target"].to(CFG["device"])
        pred = torch.clamp(netG(inp), 0, 1)

        for i in range(len(inp)):
            psnr_vals.append(compute_psnr(pred[i], tgt[i]))
            ssim_vals.append(compute_ssim(pred[i], tgt[i]))
            lpips_vals.append(lpips_loss(pred[i:i+1], tgt[i:i+1]).item())

    return {
        "count": len(psnr_vals),
        "psnr": np.mean(psnr_vals),
        "ssim": np.mean(ssim_vals),
        "lpips": np.mean(lpips_vals)
    }


def save_example_images(netG, dataset_dir, out_dir, n=5):
    """Guarda ejemplos visuales input / output / target."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = UnderwaterDataset(
        dataset_dir,
        transform=transforms.Compose([
            transforms.Resize((CFG["img_size"], CFG["img_size"])),
            transforms.ToTensor()
        ])
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    for i, batch in enumerate(loader):
        if i >= n:
            break
        inp = batch["input"].to(CFG["device"])
        tgt = batch["target"].to(CFG["device"])
        with torch.no_grad():
            pred = torch.clamp(netG(inp), 0, 1)
        grid = torch.cat([inp.cpu(), pred.cpu(), tgt.cpu()], dim=0)
        save_image(grid, out_dir / f"example_{i+1:02d}.png", nrow=3, normalize=True)


# ---------------- MAIN ----------------
def main():
    device = torch.device(CFG["device"])
    os.makedirs(CFG["out_dir"], exist_ok=True)

    # --- Load model ---
    netG = GeneratorUcolor().to(device)
    ckpt = torch.load(CFG["ckpt_path"], map_location=device)
    if isinstance(ckpt, dict) and "netG" in ckpt:
        print("🔹 Cargando checkpoint con estructura completa (contiene 'netG').")
        netG.load_state_dict(ckpt["netG"])
    else:
        print("🔹 Cargando checkpoint directo (solo pesos del generador).")
        netG.load_state_dict(ckpt)
    netG.eval()

    lpips_loss = LPIPS(net='alex').to(device)

    # --- Detectar subdatasets ---
    base_dir = Path(CFG["base_dir"])
    input_root = base_dir / "input"
    target_root = base_dir / "target"

    if not input_root.exists() or not target_root.exists():
        raise FileNotFoundError(f"No se encontraron carpetas input/target en {base_dir}")

    subdatasets = []
    for main_ds in input_root.iterdir():
        if not main_ds.is_dir():
            continue
        subdirs = [s for s in main_ds.iterdir() if s.is_dir()]
        if subdirs:
            for sub in subdirs:
                subdatasets.append(sub)
        else:
            subdatasets.append(main_ds)

    print(f"📂 Detectados {len(subdatasets)} subdatasets para evaluación:")
    for sd in subdatasets:
        print("  -", sd.relative_to(input_root))

    # --- Evaluar cada subdataset ---
    results = []
    temp_root = Path("temp_eval")
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    for sd in subdatasets:
        rel_name = str(sd.relative_to(input_root)).replace("\\", "/")
        inp_dir = input_root / rel_name
        tgt_dir = target_root / rel_name

        if not inp_dir.exists() or not tgt_dir.exists():
            print(f"⚠️  Saltando {rel_name}, falta input o target.")
            continue

        tmp_dir = temp_root / rel_name
        (tmp_dir / "input").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "target").mkdir(parents=True, exist_ok=True)

        # copiar archivos sin duplicar grandes volúmenes (solo algunos para test rápido)
        for src_dir, dst_dir in [(inp_dir, tmp_dir / "input"), (tgt_dir, tmp_dir / "target")]:
            for f in list(src_dir.glob("*"))[:CFG["balance_k"]]:
                shutil.copy(f, dst_dir / f.name)

        print(f"🔹 Evaluando subset: {rel_name}")
        res_full = evaluate_dataset(tmp_dir, netG, lpips_loss, balance_k=None)
        res_bal = evaluate_dataset(tmp_dir, netG, lpips_loss, balance_k=CFG["balance_k"])

        results.append({
            "subset": rel_name,
            "count_full": res_full["count"],
            "psnr_full": res_full["psnr"],
            "ssim_full": res_full["ssim"],
            "lpips_full": res_full["lpips"],
            "count_bal": res_bal["count"],
            "psnr_bal": res_bal["psnr"],
            "ssim_bal": res_bal["ssim"],
            "lpips_bal": res_bal["lpips"],
        })

        if CFG["save_examples"]:
            save_example_images(netG, tmp_dir, Path(CFG["out_dir"]) / rel_name.replace("/", "_"), n=CFG["num_examples"])

    # --- Resultados globales ---
    total_imgs = sum(r["count_full"] for r in results)
    mean_psnr = np.average([r["psnr_full"] for r in results], weights=[r["count_full"] for r in results])
    mean_ssim = np.average([r["ssim_full"] for r in results], weights=[r["count_full"] for r in results])
    mean_lpips = np.average([r["lpips_full"] for r in results], weights=[r["count_full"] for r in results])

    results.append({
        "subset": "GLOBAL (weighted)",
        "count_full": total_imgs,
        "psnr_full": mean_psnr,
        "ssim_full": mean_ssim,
        "lpips_full": mean_lpips,
        "count_bal": "-",
        "psnr_bal": np.mean([r["psnr_bal"] for r in results]),
        "ssim_bal": np.mean([r["ssim_bal"] for r in results]),
        "lpips_bal": np.mean([r["lpips_bal"] for r in results]),
    })

    # --- Guardar CSV ---
    csv_path = Path(CFG["out_dir"]) / f"metrics_{CFG['dataset']}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Resultados guardados en {csv_path}")
    for r in results:
        print(f"{r['subset']:<35} | PSNR {r['psnr_full']:.3f} | SSIM {r['ssim_full']:.3f} | LPIPS {r['lpips_full']:.3f}")


if __name__ == "__main__":
    main()
