import torch
import csv
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader, Dataset
import numpy as np

# config (edita)
CFG = {
    "base_dir": Path("data/processed/MIXED/test"),  # debe tener input/ y target/
    "ckpt": Path("outputs/funie_gan_mixed/ckpts/funie_best.pt"),
    "out_dir": Path("outputs/eval_simple"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch": 8,
    "size": 256,
    "save_examples": True,
    "n_examples": 6,
}

tfm = transforms.Compose([transforms.Resize((CFG["size"], CFG["size"])), transforms.ToTensor()])

# dataset que empareja por nombre de archivo dentro de dos dirs
class PairDS(Dataset):
    def __init__(self, inp_dir, tgt_dir, tfm):
        self.inp = Path(inp_dir)
        self.tgt = Path(tgt_dir)
        self.names = sorted([p.name for p in self.inp.iterdir() if p.suffix.lower() in {".jpg",".png",".jpeg",".bmp",".tif",".tiff"}])
        self.tfm = tfm
    def __len__(self): return len(self.names)
    def __getitem__(self, i):
        n = self.names[i]
        a = Image.open(self.inp / n).convert("RGB")
        b = Image.open(self.tgt / n).convert("RGB")
        return {"input": self.tfm(a), "target": self.tfm(b), "name": n}

def psnr(a,b):
    a = a.detach().cpu().numpy(); b = b.detach().cpu().numpy()
    mse = ((a - b)**2).mean()
    if mse == 0: return float("inf")
    return 20*np.log10(1.0) - 10*np.log10(mse)

def ssim(a,b):
    """
    Importa skimage aquí solo si se necesita.
    Si no está instalado devolverá None.
    """
    try:
        from skimage.metrics import structural_similarity as ssim_sk
    except Exception:
        return None
    a = a.permute(1,2,0).cpu().numpy(); b = b.permute(1,2,0).cpu().numpy()
    try:
        return float(ssim_sk(a,b, data_range=1.0, channel_axis=-1))
    except TypeError:
        return float(ssim_sk(a,b, data_range=1.0, multichannel=True))

@torch.no_grad()
def eval_pair(inp_dir, tgt_dir, netG, lpips_fn=None):
    ds = PairDS(inp_dir, tgt_dir, tfm)
    dl = DataLoader(ds, batch_size=CFG["batch"], shuffle=False)
    ps, ss, lp = [], [], []
    for b in dl:
        inp = b["input"].to(CFG["device"])
        tgt = b["target"].to(CFG["device"])
        pred = netG(inp).clamp(0,1)
        for i in range(pred.size(0)):
            ps.append(psnr(pred[i], tgt[i]))
            ss.append(ssim(pred[i], tgt[i]))
            if lpips_fn:
                lp.append(float(lpips_fn(pred[i:i+1], tgt[i:i+1])))
    return {"count": len(ps), "psnr": float(np.mean(ps)) if ps else None,
            "ssim": float(np.mean([x for x in ss if x is not None])) if ss else None,
            "lpips": float(np.mean(lp)) if lp else None}

def save_examples(netG, inp_dir, tgt_dir, out_dir, n=5):
    ds = PairDS(inp_dir, tgt_dir, tfm)
    dl = DataLoader(ds, batch_size=1, shuffle=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(dl):
        if i >= n: break
        inp = b["input"].to(CFG["device"]); tgt = b["target"].to(CFG["device"])
        with torch.no_grad():
            p = netG(inp).clamp(0,1)
        grid = torch.cat([inp.cpu(), p.cpu(), tgt.cpu()], dim=0)
        save_image(grid, out_dir / f"ex{i+1:02d}.png", nrow=3, normalize=True)

def main():
    dev = torch.device(CFG["device"])
    out = CFG["out_dir"]; out.mkdir(parents=True, exist_ok=True)

    # importador simple del generador (cambia si hace falta)
    try:
        from models.funie_gan import GeneratorUNet as Gen
    except:
        raise RuntimeError("Cambia la importación del generador al inicio del script")

    netG = Gen().to(dev)
    ck = torch.load(CFG["ckpt"], map_location=dev)
    if isinstance(ck, dict) and "netG" in ck:
        netG.load_state_dict(ck["netG"])
    else:
        netG.load_state_dict(ck)
    netG.eval()

    # lpips se importa sólo si está disponible y se necesita
    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(dev)
    except Exception:
        lpips_fn = None

    in_root = Path(CFG["base_dir"]) / "input"
    tgt_root = Path(CFG["base_dir"]) / "target"
    if not in_root.exists() or not tgt_root.exists():
        raise RuntimeError("base_dir must contain input/ and target/")

    subs = [p.name for p in sorted(in_root.iterdir()) if p.is_dir()]
    if not subs:
        subs = [""]

    rows = []
    for s in subs:
        inp = in_root / s if s else in_root
        tgt = tgt_root / s if s else tgt_root
        r = eval_pair(inp, tgt, netG, lpips_fn=lpips_fn)
        rows.append({"subset": s or ".", **r})
        if CFG["save_examples"]:
            save_examples(netG, inp, tgt, out / (s or "root"), n=CFG["n_examples"])

    total = sum(r["count"] for r in rows if r["count"])
    if total:
        mean_psnr = sum(r["psnr"] * r["count"] for r in rows if r["psnr"]) / total
        mean_ssim = sum((r["ssim"] or 0) * r["count"] for r in rows) / total
        mean_lpips = sum((r["lpips"] or 0) * r["count"] for r in rows) / total
    else:
        mean_psnr = mean_ssim = mean_lpips = None

    rows.append({"subset":"GLOBAL","count":total,"psnr":mean_psnr,"ssim":mean_ssim,"lpips":mean_lpips})

    csvp = out/"metrics.csv"
    with open(csvp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    for r in rows:
        print(f"{r['subset']:<10} n={r['count']:4} PSNR={r['psnr']:.3f} SSIM={r['ssim']:.3f} LPIPS={r['lpips']:.3f}")

if __name__ == "__main__":
    main()