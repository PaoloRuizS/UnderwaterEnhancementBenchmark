import os
from pathlib import Path
from typing import Dict
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def _is_image(fname: str) -> bool:
    return Path(fname).suffix.lower() in IMG_EXTS

class UnderwaterDataset(Dataset):
    """
    Dataset simple: espera estructura split/{input, target}/...,
    empareja por ruta relativa. Si strict_pairs=False admite inputs sin target.
    """
    def __init__(self, split_dir: str, transform=None, strict_pairs: bool = True):
        self.in_dir = os.path.join(split_dir, "input")
        self.tgt_dir = os.path.join(split_dir, "target")
        self.transform = transform
        self.strict_pairs = strict_pairs

        if not os.path.isdir(self.in_dir):
            raise FileNotFoundError(f"No input dir: {self.in_dir}")

        rels = []
        for root, _, files in os.walk(self.in_dir):
            for f in files:
                if not _is_image(f): 
                    continue
                rel = os.path.relpath(os.path.join(root, f), self.in_dir)
                tgt_path = os.path.join(self.tgt_dir, rel)
                if os.path.isfile(tgt_path) or not self.strict_pairs:
                    rels.append(rel)

        if not rels:
            raise RuntimeError(f"No images found in {self.in_dir} (strict_pairs={self.strict_pairs})")

        self.rels = sorted(rels)

    def __len__(self):
        return len(self.rels)

    def __getitem__(self, idx):
        rel = self.rels[idx]
        in_path = os.path.join(self.in_dir, rel)
        tgt_path = os.path.join(self.tgt_dir, rel)

        try:
            inp = Image.open(in_path).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            raise RuntimeError(f"Error abriendo input {in_path}") from e

        tgt = None
        if os.path.isfile(tgt_path):
            try:
                tgt = Image.open(tgt_path).convert("RGB")
            except (UnidentifiedImageError, OSError) as e:
                raise RuntimeError(f"Error abriendo target {tgt_path}") from e
        elif self.strict_pairs:
            raise RuntimeError(f"Missing target for {rel}")

        if self.transform:
            inp = self.transform(inp)
            if tgt is not None:
                tgt = self.transform(tgt)

        out = {"input": inp}
        if tgt is not None:
            out["target"] = tgt
        return out

# transforms
def build_transforms(img_size: int = 256, normalize: str = "none"):
    tfms = [T.Resize((img_size, img_size)), T.ToTensor()]
    if normalize == "minus1_1":
        tfms.append(T.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]))
    return T.Compose(tfms)

def _split_has_targets(split_dir: str) -> bool:
    tdir = os.path.join(split_dir, "target")
    if not os.path.isdir(tdir): 
        return False
    for _, _, files in os.walk(tdir):
        if any(_is_image(f) for f in files):
            return True
    return False

# dataloader builders
def get_dataloader_for_split(
    dataset_name: str,
    split: str = "train",
    batch_size: int = 8,
    num_workers: int = 2,
    img_size: int = 256,
    normalize: str = "none",
    pin_memory: bool = True,
    strict_pairs: bool = True,
) -> DataLoader:
    split_dir = os.path.join("data", "processed", dataset_name, split)
    tf = build_transforms(img_size=img_size, normalize=normalize)
    ds = UnderwaterDataset(split_dir, transform=tf, strict_pairs=strict_pairs)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split=="train"),
                      num_workers=num_workers, pin_memory=pin_memory)

def get_dataloaders(
    dataset_name: str,
    batch_size: int = 8,
    num_workers: int = 2,
    img_size: int = 256,
    normalize: str = "none",
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    out = {}
    for split in ("train","val","test"):
        split_in = os.path.join("data","processed",dataset_name,split,"input")
        if not os.path.isdir(split_in): 
            continue
        strict = _split_has_targets(os.path.join("data","processed",dataset_name,split))
        try:
            dl = get_dataloader_for_split(
                dataset_name=dataset_name, split=split, batch_size=batch_size,
                num_workers=num_workers, img_size=img_size, normalize=normalize,
                pin_memory=pin_memory, strict_pairs=strict
            )
            out[split] = dl
        except Exception:
            # si falla un split lo salto
            pass

    if not out:
        raise RuntimeError(f"No dataloaders for {dataset_name} in data/processed/{dataset_name}")
    return out
