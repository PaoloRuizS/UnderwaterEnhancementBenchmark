# scripts/dataset_loader.py
import os
from typing import Dict, List
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _is_image(fname: str) -> bool:
    return os.path.splitext(fname)[1].lower() in IMG_EXTS


class UnderwaterDataset(Dataset):
    """
    Dataset que empareja input↔target por ruta relativa.
    Si strict_pairs=False, admite ejemplos sin target (input-only).
    """
    def __init__(self, split_dir: str, transform=None, strict_pairs: bool = True):
        self.input_dir = os.path.join(split_dir, "input")
        self.target_dir = os.path.join(split_dir, "target")
        self.transform = transform
        self.strict_pairs = strict_pairs

        if not os.path.isdir(self.input_dir):
            raise FileNotFoundError(f"No existe el directorio de entrada: {self.input_dir}")

        pairs: List[str] = []
        for root, _, files in os.walk(self.input_dir):
            for f in files:
                if not _is_image(f):
                    continue
                rel = os.path.relpath(os.path.join(root, f), self.input_dir)  # p.ej. "pic_A/img001.jpg"
                tgt_path = os.path.join(self.target_dir, rel)
                if os.path.isfile(tgt_path):
                    pairs.append(rel)
                elif not self.strict_pairs:
                    pairs.append(rel)

        if len(pairs) == 0:
            raise RuntimeError(
                f"No se encontraron ejemplos válidos en:\n  input={self.input_dir}\n  target={self.target_dir}\n"
                f"(strict_pairs={self.strict_pairs})"
            )

        self.rel_paths = sorted(pairs)

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, idx: int):
        rel = self.rel_paths[idx]
        in_path = os.path.join(self.input_dir, rel)
        tg_path = os.path.join(self.target_dir, rel)

        try:
            in_img = Image.open(in_path).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            raise RuntimeError(f"Error abriendo input: {in_path}") from e

        tg_img = None
        if os.path.isfile(tg_path):
            try:
                tg_img = Image.open(tg_path).convert("RGB")
            except (UnidentifiedImageError, OSError) as e:
                raise RuntimeError(f"Error abriendo target: {tg_path}") from e
        elif self.strict_pairs:
            raise RuntimeError(f"Falta target para: {rel}")

        if self.transform:
            in_img = self.transform(in_img)
            if tg_img is not None:
                tg_img = self.transform(tg_img)

        sample = {"input": in_img}
        if tg_img is not None:
            sample["target"] = tg_img
        return sample


def build_transforms(img_size: int = 256, normalize: str = "none"):
    """
    normalize:
      - "none" -> tensores en [0,1]
      - "minus1_1" -> tensores en [-1,1] (mean=0.5,std=0.5), típico en GANs
    """
    tfms = [transforms.Resize((img_size, img_size)), transforms.ToTensor()]
    if normalize == "minus1_1":
        tfms.append(transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                         std=[0.5, 0.5, 0.5]))
    return transforms.Compose(tfms)


def _split_has_targets(split_dir: str) -> bool:
    """
    Devuelve True si existe 'target' con al menos un archivo imagen en algún nivel.
    """
    tgt_root = os.path.join(split_dir, "target")
    if not os.path.isdir(tgt_root):
        return False
    for root, _, files in os.walk(tgt_root):
        if any(_is_image(f) for f in files):
            return True
    return False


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
    transform = build_transforms(img_size=img_size, normalize=normalize)
    dataset = UnderwaterDataset(split_dir, transform=transform, strict_pairs=strict_pairs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def get_dataloaders(
    dataset_name: str,
    batch_size: int = 8,
    num_workers: int = 2,
    img_size: int = 256,
    normalize: str = "none",
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """
    Devuelve un diccionario con los DataLoaders disponibles por split.
    Detecta automáticamente si el split es solo-input (sin target) y desactiva strict_pairs.
    """
    dataloaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        split_input = os.path.join("data", "processed", dataset_name, split, "input")
        if not os.path.isdir(split_input):
            continue

        # strict_pairs=True si hay targets; False si es input-only (p.ej. RUIE/test)
        strict_pairs = _split_has_targets(os.path.join("data", "processed", dataset_name, split))

        try:
            dl = get_dataloader_for_split(
                dataset_name=dataset_name,
                split=split,
                batch_size=batch_size,
                num_workers=num_workers,
                img_size=img_size,
                normalize=normalize,
                pin_memory=pin_memory,
                strict_pairs=strict_pairs,
            )
            dataloaders[split] = dl
        except Exception:
            # Si un split falla (vacío o sin pares), lo omitimos sin romper todo
            pass

    if not dataloaders:
        raise RuntimeError(f"No se pudo construir ningún DataLoader para '{dataset_name}'. "
                           f"Revisa la estructura en data/processed/{dataset_name}")
    return dataloaders