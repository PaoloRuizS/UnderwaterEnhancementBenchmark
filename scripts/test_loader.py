# scripts/test_loader.py
import os
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from dataset_loader import get_dataloaders

def visualize_batch(batch, title="Batch", save_path=None):
    inputs = batch["input"]
    targets = batch.get("target", None)  # puede no existir en test-only

    grid_inp = make_grid(inputs, nrow=4, normalize=True)

    if targets is not None:
        grid_tgt = make_grid(targets, nrow=4, normalize=True)
        plt.figure(figsize=(12, 6))
        plt.suptitle(title)
        plt.subplot(1, 2, 1)
        plt.imshow(grid_inp.permute(1, 2, 0))
        plt.title("Input")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(grid_tgt.permute(1, 2, 0))
        plt.title("Target")
        plt.axis("off")
    else:
        plt.figure(figsize=(6, 6))
        plt.suptitle(title + " (solo input)")
        plt.imshow(grid_inp.permute(1, 2, 0))
        plt.title("Input")
        plt.axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()

def test_dataset(dataset_name, img_size=256, normalize="none"):
    print(f"\n=== Probando {dataset_name} ===")
    dataloaders = get_dataloaders(
        dataset_name,
        batch_size=4,
        num_workers=0,   # en Windows es más estable para pruebas
        img_size=img_size,
        normalize=normalize,
        # strict_pairs  <-- ELIMINADO
    )

    for split, loader in dataloaders.items():
        try:
            batch = next(iter(loader))
            in_shape = tuple(batch["input"].shape)
            tgt_shape = tuple(batch["target"].shape) if "target" in batch else None
            print(f"✅ {dataset_name} [{split}] -> input {in_shape}" + (f", target {tgt_shape}" if tgt_shape else ""))

            save_path = os.path.join("data", "preview", f"{dataset_name}_{split}.png")
            visualize_batch(batch, title=f"{dataset_name} [{split}]", save_path=save_path)

        except StopIteration:
            print(f"⚠️ {dataset_name} [{split}] está vacío (sin imágenes).")
        except Exception as e:
            print(f"❌ Error en {dataset_name} [{split}]: {e}")

if __name__ == "__main__":
    # Ajusta normalize="minus1_1" si vas a entrenar GANs (escala a [-1,1])
    for name in ["EUVP", "UIEB", "RUIE"]:
        test_dataset(name, img_size=256, normalize="none")
