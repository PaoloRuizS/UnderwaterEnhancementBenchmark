import importlib, time, csv
from pathlib import Path
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

# config (modifica)
CFG = {
    "train_dir": Path("data/processed/MIXED_512/train"),
    "val_dir": Path("data/processed/MIXED_512/val"),
    "out_dir": Path("outputs/simple"),
    "batch_size": 4,
    "img_size": 512,
    "epochs": 30,
    "lr": 1e-4,
    "lambda_l1": 100.0,
    "gen_path": "models.utrans:UTransNet",  # module:Class
    "use_disc": False,
    "disc_path": None,
    "save_samples_every": 5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# optional psnr/ssim
try:
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
    HAVE_SK = True
except:
    HAVE_SK = False

# utils
def load_class(spec):
    m,c = spec.split(":")
    return getattr(importlib.import_module(m), c)

def loader(path):
    from scripts.dataset_loader import UnderwaterDataset
    t = transforms.Compose([transforms.Resize((CFG["img_size"],CFG["img_size"])), transforms.ToTensor()])
    return DataLoader(UnderwaterDataset(path, transform=t), batch_size=CFG["batch_size"], shuffle=True, num_workers=2, pin_memory=True)

def save_epoch_csv(out, logs):
    p = out/"logs"/"epochs.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch","train_l1","val_l1","val_psnr","val_ssim","val_time"])
        for i in range(len(logs["epoch"])):
            w.writerow([
                logs["epoch"][i],
                logs["train_l1"][i],
                logs["val_l1"][i],
                logs["val_psnr"][i],
                logs["val_ssim"][i],
                logs["val_time"][i],
            ])

# validate simple
def validate(gen, valloader, l1, device):
    gen.eval()
    Ls=[]
    ps, ss = [], []
    t0=time.time()
    with torch.no_grad():
        for b in valloader:
            inp=b["input"].to(device); tgt=b["target"].to(device)
            out=gen(inp).clamp(0,1)
            Ls.append(l1(out,tgt).item())
            if HAVE_SK:
                o=out.cpu().numpy(); t=tgt.cpu().numpy()
                for i in range(o.shape[0]):
                    p = o[i].transpose(1,2,0); q = t[i].transpose(1,2,0)
                    ps.append(psnr_fn(q,p,data_range=1.0))
                    try: ss.append(ssim_fn(q,p,multichannel=True,data_range=1.0))
                    except: ss.append(None)
    gen.train()
    return (sum(Ls)/len(Ls) if Ls else None,
            (sum(ps)/len(ps)) if ps else None,
            (sum([x for x in ss if x is not None])/len([x for x in ss if x is not None])) if ss else None,
            time.time()-t0)

def main():
    dev = torch.device(CFG["device"])
    out = CFG["out_dir"]; out.mkdir(parents=True, exist_ok=True)
    (out/"samples").mkdir(parents=True, exist_ok=True)

    train_loader = loader(CFG["train_dir"])
    val_loader = loader(CFG["val_dir"])

    Gen = load_class(CFG["gen_path"]); gen = Gen().to(dev)
    Disc = load_class(CFG["disc_path"]).to(dev) if CFG["use_disc"] and CFG["disc_path"] else None

    opt_g = optim.Adam(gen.parameters(), lr=CFG["lr"])
    opt_d = optim.Adam(Disc.parameters(), lr=CFG["lr"]) if Disc else None
    l1 = nn.L1Loss()

    logs = {"epoch":[], "train_l1":[], "val_l1":[], "val_psnr":[], "val_ssim":[], "val_time":[]}

    best = 1e9
    step = 0
    for e in range(1, CFG["epochs"]+1):
        ssum=0.0; n=0
        for b in train_loader:
            inp=b["input"].to(dev); tgt=b["target"].to(dev)
            opt_g.zero_grad()
            outp = gen(inp)
            loss = l1(outp, tgt)
            loss_total = CFG["lambda_l1"]*loss
            loss_total.backward(); opt_g.step()
            ssum += loss.item()*inp.size(0); n += inp.size(0)
            step+=1
        train_mean = ssum/max(n,1)

        val_l, vp, vs, vt = validate(gen, val_loader, l1, dev)
        logs["epoch"].append(e); logs["train_l1"].append(train_mean)
        logs["val_l1"].append(val_l); logs["val_psnr"].append(vp); logs["val_ssim"].append(vs); logs["val_time"].append(vt)

        print(f"Epoch {e}/{CFG['epochs']} | train_l1={train_mean:.4f} val_l1={val_l:.4f} psnr={vp} ssim={vs}")

        if e % CFG["save_samples_every"] == 0 or e==CFG["epochs"]:
            s = next(iter(val_loader))
            inp=s["input"].to(dev); tgt=s["target"].to(dev)
            with torch.no_grad():
                p = gen(inp).clamp(0,1)
            grid = torch.cat([inp.cpu(), p.cpu(), tgt.cpu()], dim=0)
            save_image(grid, out/"samples"/f"ep{e:03d}.png", nrow=3, normalize=True)

        # checkpoints
        torch.save({"gen":gen.state_dict(),"epoch":e}, out/"latest.pt")
        if val_l is not None and val_l < best:
            best = val_l
            torch.save({"gen":gen.state_dict(),"epoch":e}, out/"best.pt")

        save_epoch_csv(out, logs)

    print("done. out:", out)

if __name__ == "__main__":
    main()