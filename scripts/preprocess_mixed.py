import os
import random
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# --- Config ---
RAW_UIEB_RAW = r"data/UIEB/raw"
RAW_UIEB_REF = r"data/UIEB/reference"
RAW_EUVP = r"data/EUVP/Paired"
TARGET_SIZE = (512, 512)
OUTPUT_DIR = r"data/processed/MIXED_512"

# Tamaños de splits
N_TRAIN = 2000
N_VAL = 400
N_TEST_UIEB = 1000
TRAIN_UIEB = 700   # cuántas del train provienen de UIEB
TRAIN_EUVP = N_TRAIN - TRAIN_UIEB
VAL_UIEB = 150
VAL_EUVP = N_VAL - VAL_UIEB

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_image(fname: str) -> bool:
    return os.path.splitext(fname)[1].lower() in IMG_EXTS


def safe_open_resize(path: str, size):
    try:
        img = Image.open(path).convert("RGB")
        return img.resize(size)
    except (UnidentifiedImageError, OSError):
        return None


def ensure_dirs(base, subfolders=None):
    for split in ["train", "val", "test"]:
        if split == "test" and subfolders:
            for sub in subfolders:
                for sub2 in ["input", "target"]:
                    os.makedirs(os.path.join(base, split, sub2, sub), exist_ok=True)
        else:
            for sub in ["input", "target"]:
                os.makedirs(os.path.join(base, split, sub), exist_ok=True)


# --- UIEB helper ---
def load_uieb_pairs():
    raws = [f for f in sorted(os.listdir(RAW_UIEB_RAW)) if is_image(f)]
    refs = set(f for f in os.listdir(RAW_UIEB_REF) if is_image(f))
    pairs = [f for f in raws if f in refs]
    random.shuffle(pairs)
    return pairs


# --- EUVP helper ---
def load_euvp_pairs():
    subdatasets = [d for d in os.listdir(RAW_EUVP)
                   if os.path.isdir(os.path.join(RAW_EUVP, d))]
    all_pairs = []
    for sub in subdatasets:
        a_dir = os.path.join(RAW_EUVP, sub, "trainA")
        b_dir = os.path.join(RAW_EUVP, sub, "trainB")
        if not os.path.isdir(a_dir) or not os.path.isdir(b_dir):
            continue
        a_imgs = [f for f in sorted(os.listdir(a_dir)) if is_image(f)]
        b_imgs = [f for f in sorted(os.listdir(b_dir)) if is_image(f)]
        paired = list(zip(a_imgs, b_imgs))
        all_pairs.extend([(sub, a, b) for a, b in paired])
    random.shuffle(all_pairs)
    return all_pairs


# --- Guardado de imágenes ---
def save_pair(img_in_path, img_gt_path, out_dir, split, name, subfolder=None):
    img_in = safe_open_resize(img_in_path, TARGET_SIZE)
    img_gt = safe_open_resize(img_gt_path, TARGET_SIZE)
    if img_in is None or img_gt is None:
        return
    if subfolder:
        img_in.save(os.path.join(out_dir, split, "input", subfolder, name))
        img_gt.save(os.path.join(out_dir, split, "target", subfolder, name))
    else:
        img_in.save(os.path.join(out_dir, split, "input", name))
        img_gt.save(os.path.join(out_dir, split, "target", name))


# --- Procesamiento principal ---
def process_mixed():
    ensure_dirs(OUTPUT_DIR, subfolders=["UIEB", "EUVP/underwater_dark", "EUVP/underwater_imagenet", "EUVP/underwater_scenes"])

    print("=== Cargando UIEB y EUVP ===")
    uieb_pairs = load_uieb_pairs()
    euvp_pairs = load_euvp_pairs()

    print(f"UIEB total: {len(uieb_pairs)}, EUVP total: {len(euvp_pairs)}")

    # Train + Val
    uieb_train = uieb_pairs[:TRAIN_UIEB + VAL_UIEB]
    euvp_train = euvp_pairs[:TRAIN_EUVP + VAL_EUVP]

    uieb_train_split = uieb_train[:TRAIN_UIEB]
    uieb_val_split = uieb_train[TRAIN_UIEB:]
    euvp_train_split = euvp_train[:TRAIN_EUVP]
    euvp_val_split = euvp_train[TRAIN_EUVP:]

    # --- Train (UIEB + EUVP) ---
    print(f"Creando TRAIN ({len(uieb_train_split) + len(euvp_train_split)} imágenes)")
    for name in tqdm(uieb_train_split, desc="UIEB train"):
        save_pair(os.path.join(RAW_UIEB_RAW, name), os.path.join(RAW_UIEB_REF, name), OUTPUT_DIR, "train", name)
    for sub, a, b in tqdm(euvp_train_split, desc="EUVP train"):
        save_pair(os.path.join(RAW_EUVP, sub, "trainA", a), os.path.join(RAW_EUVP, sub, "trainB", b), OUTPUT_DIR, "train", f"{sub}_{a}")

    # --- Val (UIEB + EUVP) ---
    print(f"Creando VAL ({len(uieb_val_split) + len(euvp_val_split)} imágenes)")
    for name in tqdm(uieb_val_split, desc="UIEB val"):
        save_pair(os.path.join(RAW_UIEB_RAW, name), os.path.join(RAW_UIEB_REF, name), OUTPUT_DIR, "val", name)
    for sub, a, b in tqdm(euvp_val_split, desc="EUVP val"):
        save_pair(os.path.join(RAW_EUVP, sub, "trainA", a), os.path.join(RAW_EUVP, sub, "trainB", b), OUTPUT_DIR, "val", f"{sub}_{a}")

    # --- Test ---
    print(f"Creando TEST separado")
    # UIEB test (1000 imágenes)
    for name in tqdm(uieb_pairs[-N_TEST_UIEB:], desc="UIEB test"):
        save_pair(os.path.join(RAW_UIEB_RAW, name), os.path.join(RAW_UIEB_REF, name), OUTPUT_DIR, "test", name, "UIEB")

    # EUVP test (todas las subcarpetas)
    subdatasets = [d for d in os.listdir(RAW_EUVP)
                   if os.path.isdir(os.path.join(RAW_EUVP, d))]
    for sub in subdatasets:
        a_dir = os.path.join(RAW_EUVP, sub, "trainA")
        b_dir = os.path.join(RAW_EUVP, sub, "trainB")
        if not os.path.isdir(a_dir) or not os.path.isdir(b_dir):
            continue
        a_imgs = [f for f in sorted(os.listdir(a_dir)) if is_image(f)][:300]  # límite 300 por subdataset
        for a in tqdm(a_imgs, desc=f"EUVP {sub} test"):
            b_path = os.path.join(b_dir, a)
            if not os.path.exists(b_path):
                continue
            save_pair(os.path.join(a_dir, a), b_path, OUTPUT_DIR, "test", a, f"EUVP/{sub}")

    print("\n✅ Dataset mixto creado en:", OUTPUT_DIR)


if __name__ == "__main__":
    process_mixed()
