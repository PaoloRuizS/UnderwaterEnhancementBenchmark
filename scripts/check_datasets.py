import os

def count_images(path):
    exts = ('.jpg', '.jpeg', '.png')
    count = 0
    for root, _, files in os.walk(path):
        count += sum(1 for f in files if f.lower().endswith(exts))
    return count

datasets = {
    "EUVP (Paired)": "data/EUVP/Paired",
    "EUVP (Unpaired)": "data/EUVP/Unpaired",
    "UIEB (raw)": "data/UIEB/raw",
    "RUIE": "data/RUIE",
}

for name, path in datasets.items():
    exists = os.path.exists(path)
    imgs = count_images(path) if exists else 0
    print(f"{name:15} -> exists: {exists} | images: {imgs}")

