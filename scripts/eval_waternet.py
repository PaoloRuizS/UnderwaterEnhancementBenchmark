import os
from pathlib import Path
from tqdm import tqdm
import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

from models.waternet import WaterNet
from scripts.dataset_waternet import WaterNetDataset


# ---------------- CONFIG ----------------
CFG = {
    "dataset_dir": "data/processed/EUVP/Unpaired/validation",  # o MIXED_512/test/input
    "ckpt_path": "outputs/waternet_euvp_unsupervised/ckpts/waternet_best.pt",
    "out_dir": "outputs/eval_waternet_EUVP_visual",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "img_size": 256,
    "num_samples": None,  # o None para procesarlas todas
}


# ---------------- MAIN ----------------
@torch.no_grad()
def main():
    os.makedirs(CFG["out_dir"], exist_ok=True)
    device = torch.device(CFG["device"])
    print(f"🚀 Evaluando WaterNet en {device}...")

    # Cargar modelo
    net = WaterNet().to(device)
    ckpt = torch.load(CFG["ckpt_path"], map_location=device)
    if "net" in ckpt:
        net.load_state_dict(ckpt["net"])
    else:
        net.load_state_dict(ckpt)
    net.eval()
    print(f"✅ Modelo cargado desde {CFG['ckpt_path']}")

    # Dataset
    dataset = WaterNetDataset(CFG["dataset_dir"], img_size=CFG["img_size"])
    if CFG["num_samples"]:
        dataset.files = dataset.files[:CFG["num_samples"]]

    transform = transforms.Compose([
        transforms.Resize((CFG["img_size"], CFG["img_size"])),
        transforms.ToTensor()
    ])

    # Procesar imágenes
    for idx in tqdm(range(len(dataset)), desc="Procesando imágenes"):
        sample = dataset[idx]
        inp = sample["input"].unsqueeze(0).to(device)

        # Generar mejora
        pred = torch.clamp(net(inp), 0, 1)

        # Guardar comparación (input base + pred)
        input_base = inp[:, :3, :, :].cpu()
        comparison = torch.cat([input_base, pred.cpu()], dim=0)
        save_path = Path(CFG["out_dir"]) / f"result_{idx:04d}.png"
        save_image(comparison, save_path, nrow=2, normalize=True)

    print(f"\n✅ Resultados visuales guardados en {CFG['out_dir']}")
    print("🖼️  Cada imagen contiene [original | mejorada].")


if __name__ == "__main__":
    main()
