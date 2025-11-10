import os
import random
import shutil
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# --- Config ---
RAW_DIR_EUVP = r"data/EUVP/Paired"       # contiene underwater_dark, underwater_imagenet, underwater_scenes
RAW_DIR_UIEB_RAW = r"data/UIEB/raw"
RAW_DIR_UIEB_REF = r"data/UIEB/reference"
RAW_DIR_RUIE = r"data/RUIE"              # contiene pic_A ... pic_E / JPEGImages
TARGET_SIZE = (256, 256)
OUTPUT_DIR = r"data/processed"
TRAIN_SPLIT = 0.8

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --- Utils ---
def is_image(fname: str) -> bool:
    return os.path.splitext(fname)[1].lower() in IMG_EXTS

def safe_open_resize(path: str, size):
    """Abre imagen y reescala; devuelve None si falla."""
    try:
        img = Image.open(path).convert("RGB")
        return img.resize(size)
    except (UnidentifiedImageError, OSError):
        return None

def ensure_dirs_for(dataset_name: str, subfolders=None, for_test=False):
    """
    Crea estructura:
      data/processed/<dataset>/(train|val|test)/(input|target)/[subfolder?]/ 
    """
    base = os.path.join(OUTPUT_DIR, dataset_name)
    os.makedirs(base, exist_ok=True)
    splits = ["test"] if for_test else ["train", "val"]
    for split in splits:
        for sub in ["input", "target"]:
            if subfolders:
                for s in subfolders:
                    os.makedirs(os.path.join(base, split, sub, s), exist_ok=True)
            else:
                os.makedirs(os.path.join(base, split, sub), exist_ok=True)
    return base


# --- EUVP (paired) : combina TODOS los subdatasets ---
def process_euvp_all(base_input_dir: str, out_root: str, train_split=TRAIN_SPLIT):
    """
    Busca pares en:
      data/EUVP/Paired/<subdataset>/(trainA|trainB)/*
    y guarda en:
      data/processed/EUVP/(train|val)/(input|target)/<subdataset>/
    """
    subdatasets = [d for d in os.listdir(base_input_dir)
                   if os.path.isdir(os.path.join(base_input_dir, d))]
    ensure_dirs_for("EUVP", subfolders=subdatasets, for_test=False)

    total_train = 0
    total_val = 0

    for sub in subdatasets:
        a_dir = os.path.join(base_input_dir, sub, "trainA")
        b_dir = os.path.join(base_input_dir, sub, "trainB")
        if not (os.path.isdir(a_dir) and os.path.isdir(b_dir)):
            continue

        a_imgs = [f for f in sorted(os.listdir(a_dir)) if is_image(f)]
        b_imgs = [f for f in sorted(os.listdir(b_dir)) if is_image(f)]
        paired = list(zip(a_imgs, b_imgs))
        random.shuffle(paired)

        split_idx = int(len(paired) * train_split)
        train_set, val_set = paired[:split_idx], paired[split_idx:]
        print(f"EUVP/{sub}: {len(train_set)} train, {len(val_set)} val")

        for split_name, subset in (("train", train_set), ("val", val_set)):
            for a_name, b_name in tqdm(subset, desc=f"{sub} {split_name}"):
                a_path = os.path.join(a_dir, a_name)
                b_path = os.path.join(b_dir, b_name)

                img_in = safe_open_resize(a_path, TARGET_SIZE)
                img_gt = safe_open_resize(b_path, TARGET_SIZE)
                if img_in is None or img_gt is None:
                    continue

                img_in.save(os.path.join(out_root, split_name, "input", sub, a_name))
                img_gt.save(os.path.join(out_root, split_name, "target", sub, b_name))

        total_train += len(train_set)
        total_val += len(val_set)

    print(f"✔ EUVP total: {total_train} train, {total_val} val")


# --- UIEB (paired real): empareja raw ↔ reference por nombre ---
def process_uieb(raw_dir: str, ref_dir: str, out_root: str, train_split=TRAIN_SPLIT):
    """
    Empareja por nombre exacto:
      data/UIEB/raw/<name>  ↔  data/UIEB/reference/<name>
    Guarda en:
      data/processed/UIEB/(train|val)/(input|target)/
    """
    ensure_dirs_for("UIEB", for_test=False)

    raw_files = [f for f in sorted(os.listdir(raw_dir)) if is_image(f)]
    ref_files = set(f for f in os.listdir(ref_dir) if is_image(f))

    pairs = [f for f in raw_files if f in ref_files]
    random.shuffle(pairs)

    split_idx = int(len(pairs) * train_split)
    train_set, val_set = pairs[:split_idx], pairs[split_idx:]
    print(f"UIEB: {len(train_set)} train, {len(val_set)} val (de {len(pairs)} pares)")

    for split_name, subset in (("train", train_set), ("val", val_set)):
        for name in tqdm(subset, desc=f"UIEB {split_name}"):
            in_path = os.path.join(raw_dir, name)
            gt_path = os.path.join(ref_dir, name)

            img_in = safe_open_resize(in_path, TARGET_SIZE)
            img_gt = safe_open_resize(gt_path, TARGET_SIZE)
            if img_in is None or img_gt is None:
                continue

            img_in.save(os.path.join(out_root, split_name, "input", name))
            img_gt.save(os.path.join(out_root, split_name, "target", name))


# --- RUIE (sin pares): usa TODOS los subsets pic_* en TEST ---
def process_ruie_all(base_dir: str, out_root: str):
    """
    Busca en:
      data/RUIE/pic_X/JPEGImages/*
    y guarda todo en:
      data/processed/RUIE/test/(input|target)/pic_X/
    """
    subsets = [d for d in os.listdir(base_dir)
               if os.path.isdir(os.path.join(base_dir, d))]
    ensure_dirs_for("RUIE", subfolders=subsets, for_test=True)

    total = 0
    for sub in subsets:
        jpeg_dir = os.path.join(base_dir, sub, "JPEGImages")
        if not os.path.isdir(jpeg_dir):
            continue
        imgs = [f for f in sorted(os.listdir(jpeg_dir)) if is_image(f)]
        total += len(imgs)

        for name in tqdm(imgs, desc=f"RUIE {sub} test"):
            path = os.path.join(jpeg_dir, name)
            img = safe_open_resize(path, TARGET_SIZE)
            if img is None:
                continue

            img.save(os.path.join(out_root, "test", "input", sub, name))
            # img.save(os.path.join(out_root, "test", "target", sub, name))  # duplicado para compatibilidad

    print(f"✔ RUIE total test imgs: {total}")


# --- NUEVA FUNCIÓN: mezcla UIEB + EUVP ---
def create_mixed_dataset(out_root="data/processed/UIEB_EUVP_mix",
                         n_uieb=700, n_euvp=1300, seed=42):
    """
    Crea un dataset combinado UIEB + EUVP (train/val) a partir de los datasets ya procesados.
    No reescala ni reprocese imágenes: solo copia archivos ya existentes.
    """
    random.seed(seed)
    os.makedirs(out_root, exist_ok=True)

    for split in ["train", "val"]:
        os.makedirs(os.path.join(out_root, split, "input"), exist_ok=True)
        os.makedirs(os.path.join(out_root, split, "target"), exist_ok=True)

    # --- UIEB ---
    uieb_root = "data/processed/UIEB"
    uieb_inputs = [os.path.join(uieb_root, "train", "input", f)
                   for f in os.listdir(os.path.join(uieb_root, "train", "input"))
                   if is_image(f)]

    # --- EUVP ---
    euvp_root = "data/processed/EUVP"
    euvp_inputs = []
    for sub in os.listdir(os.path.join(euvp_root, "train", "input")):
        sub_in = os.path.join(euvp_root, "train", "input", sub)
        if not os.path.isdir(sub_in):
            continue
        for f in os.listdir(sub_in):
            if is_image(f):
                euvp_inputs.append(os.path.join(sub_in, f))

    # --- Selección ---
    random.shuffle(uieb_inputs)
    random.shuffle(euvp_inputs)

    selected_uieb = uieb_inputs[:n_uieb]
    selected_euvp = euvp_inputs[:n_euvp]

    print(f"Creando dataset mixto con {len(selected_uieb)} UIEB + {len(selected_euvp)} EUVP imágenes...")

    def copy_pair(inp_path, dst_root):
        name = os.path.basename(inp_path)
        tgt_path = inp_path.replace("\\input\\", "\\target\\").replace("/input/", "/target/")
        if not os.path.exists(tgt_path):
            return
        shutil.copy(inp_path, os.path.join(dst_root, "train", "input", name))
        shutil.copy(tgt_path, os.path.join(dst_root, "train", "target", name))

    for path in tqdm(selected_uieb, desc="Copiando UIEB"):
        copy_pair(path, out_root)

    for path in tqdm(selected_euvp, desc="Copiando EUVP"):
        copy_pair(path, out_root)

    # --- Crear validación (10%) ---
    all_train = [f for f in os.listdir(os.path.join(out_root, "train", "input")) if is_image(f)]
    val_count = int(0.1 * len(all_train))
    val_samples = random.sample(all_train, val_count)
    print(f"Moviendo {val_count} imágenes a validación...")

    for f in val_samples:
        shutil.move(os.path.join(out_root, "train", "input", f),
                    os.path.join(out_root, "val", "input", f))
        shutil.move(os.path.join(out_root, "train", "target", f),
                    os.path.join(out_root, "val", "target", f))

    print(f"✅ Dataset mixto creado en: {out_root}")
    print(f"Total: {len(all_train)} imágenes (train+val)")


# --- MAIN ---
def main():
    # Si ya tienes EUVP, UIEB y RUIE procesados, comenta las siguientes líneas:
    # print("=== Procesando EUVP ===")
    # process_euvp_all(RAW_DIR_EUVP, os.path.join(OUTPUT_DIR, "EUVP"))

    # print("\n=== Procesando UIEB ===")
    # process_uieb(RAW_DIR_UIEB_RAW, RAW_DIR_UIEB_REF, os.path.join(OUTPUT_DIR, "UIEB"))

    # print("\n=== Procesando RUIE ===")
    # process_ruie_all(RAW_DIR_RUIE, os.path.join(OUTPUT_DIR, "RUIE"))

    print("\n=== Creando dataset mixto UIEB + EUVP ===")
    create_mixed_dataset()

    print("\n✅ Dataset mixto creado correctamente. Salida en:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
