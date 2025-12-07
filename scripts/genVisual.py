import random
from pathlib import Path
import torch
from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from PIL import Image

# Config (modifica rápidamente)
CFG = {
    "val_dir": "data/processed/MIXED_512/val",   # carpeta del split (contiene input/ target/)
    "ckpt": "outputs/utrans_mixed_512/ckpts/utrans_best.pt",
    "out": "outputs/val_panel5.png",
    "img_size": 512,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "n_examples": 6,   # número de ejemplos aleatorios (usa 5 o 10 si quieres)
    "seed": 42,
}

# --- dataset minimal (usa tu UnderwaterDataset si prefieres) ---
from scripts.dataset_loader import UnderwaterDataset

tfm = transforms.Compose([
    transforms.Resize((CFG["img_size"], CFG["img_size"])),
    transforms.ToTensor()
])

def load_model_from_ckpt(ckpt_path, device):
    # intenta import dinámico del generador más común (ajusta si hace falta)
    try:
        from models.utrans import UTransNet as Gen
    except Exception:
        # si no está, intenta FunIE-GAN Gen (cambia según tu repo)
        try:
            from models.funie_gan import GeneratorUNet as Gen
        except Exception:
            raise RuntimeError("Edita el script para importar tu clase generadora correcta.")
    net = Gen().to(device)
    ck = torch.load(ckpt_path, map_location=device)
    if isinstance(ck, dict) and "netG" in ck:
        net.load_state_dict(ck["netG"])
    else:
        net.load_state_dict(ck)
    net.eval()
    return net

def make_panel():
    random.seed(CFG["seed"])
    dev = torch.device(CFG["device"])
    out_path = Path(CFG["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = UnderwaterDataset(CFG["val_dir"], transform=tfm, strict_pairs=True)
    n_total = len(ds)
    if n_total == 0:
        raise RuntimeError("Dataset vacío o ruta inválida: " + CFG["val_dir"])

    n = min(CFG["n_examples"], n_total)
    idxs = random.sample(range(n_total), n)

    netG = load_model_from_ckpt(CFG["ckpt"], dev)

    # build list of images: for each idx we append input, pred, target
    imgs = []
    names = []
    with torch.no_grad():
        for i, idx in enumerate(idxs):
            sample = ds[idx]
            inp = sample["input"].unsqueeze(0).to(dev)   # 1,C,H,W
            tgt = sample["target"].unsqueeze(0).to(dev)
            pred = torch.clamp(netG(inp), 0, 1)

            # convert to cpu tensors for save_image
            inp_cpu = inp.cpu().squeeze(0)
            pred_cpu = pred.cpu().squeeze(0)
            tgt_cpu = tgt.cpu().squeeze(0)

            imgs.extend([inp_cpu, pred_cpu, tgt_cpu])
            names.append(sample.get("name", f"idx{idx}"))

    # save a single grid: nrow=3 so each row has 3 images (input,pred,target) repeated per example,
    # but torchvision arranges horizontally then next row; to get one example per row we set nrow=3
    # and the list is [in1,pred1,tgt1, in2,pred2,tgt2, ...] so rows = ceil(len(imgs)/3) -> n examples
    save_image(imgs, out_path, nrow=3, normalize=True)
    print(f"Saved panel with {n} examples to {out_path}")

if __name__ == "__main__":
    make_panel()
