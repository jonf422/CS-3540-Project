#builds a patch dataset for carrot vs weed
"""Dataset contains small squared crops from the full size photos, each centered on one plant pixel and labeled by that pixel."""


# 0 = weed, 1 = crop (carrot)

#patches for each split come ONLY from the image IDs in that split's text file

import argparse
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pixel_annotations import png_to_labels

DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(HERE, f"patches_{PATCH}")

WEED_LABEL, CROP_LABEL = 1, 2
SEED = 42

#returns a list of strings that are image IDs from one of the split files
def load_ids(split):
    with open(os.path.join(ROOT, f"{split}.txt")) as f:
        return [line.strip() for line in f if line.strip()]

#chooses which plant pixels will become patch centers
#returns an array of (row, col) pairs
def pick_positions(labels, per_image, balanced, rng):
    if balanced:
        k = per_image // 2
        weed = np.argwhere(labels == WEED_LABEL)
        crop = np.argwhere(labels == CROP_LABEL)
        weed = weed[rng.choice(len(weed), min(k,len(weed)), replace = False)]
        crop = crop[rng.choice(len(crop), min(k, len(crop)), replace = False)]
        return np.concatenate([weed, crop])
    plant = np.argwhere(labels > 0)
    return plant[rng.choice(len(plant), min(per_image, len(plant)), replace = False)]

#turns one splits images into arrays of patches and labels
def extract_split(split, patch, per_image, balanced):
    rng = np.random.default_rng(SEED)
    half = patch // 2
    X, y , ids, rows, cols = [], [], [], [], []
    
    for id_ in load_ids(split):
        img = np.array(Image.open(os.path.join(DATA_DIR, "images", f"{id_}_image.png")).convert("RGB"))
        labels = png_to_labels(os.path.join(DATA_DIR, "annotations",f"{id_}_annotation.png"))
        #pad so patches centered near the border dont fall off the image
        padded = np.pad(img, ((half, half), (half, half), (0,0)), mode = "reflect")

        for r, c in pick_positions(labels, per_image, balanced, rng):
            X.append(padded[r:r + patch, c:c + patch])
            y.append(0 if labels[r,c] == WEED_LABEL else 1)
            ids.append(int(id_)); rows.append(int(r)); cols.append(int(c))
    
    return {
        "X": np.stack(X).astype(np.uint8),
        "y": np.array(y, dtype=np.int64),
        "image_id": np.array(ids), "row":np.array(rows), "col":np.array(cols),
    }

#writes splits patch data to a file so we only have to extract once
def save_split(split, data):
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(OUT_DIR, f"{split}.npz"), **data)

#returns X, y, and the positions.
def load_patches(split):
    d = np.load(os.path.join(OUT_DIR, f"{split}.npz"))
    return d["X"], d["y"], d["image_id"], d["row"], d["col"]

#Grid of real patches to sanity check labels
#top row weed, bottom row crop
def save_preview(data, n=8):
    rng= np.random.default_rng(SEED)
    fig, ax = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for row, (cls, name) in enumerate([(0,"weed"), (1, "crop")]):
        idx = np.flatnonzero(data["y"] == cls)
        idx = rng.choice(idx, min(n, len(idx)), replace=False)
        for col in range(n):
            ax[row, col].axis("off")
            if col < len(idx):
                ax[row, col].imshow(data["X"][idx[col]])
                ax[row, col].set_title(f"{name} (img {data['image_id'][idx[col]]})",fontsize = 8)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "preview.png")
    plt.savefig(out, dpi=120)
    print(f"Saved {out} <- LOOK AT THIS: do the 'crop' patches look like carrots?")

def main():
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", type = int, default = 32, help = "patch size in pixels")
    parser.add_argument("--train-per-image", type = int, default = 500)
    parser.add_argument("--eval-per-image", type = int, default = 1000)
    args = parser.parse_args()

    OUT_DIR = os.path.join(HERE, f"patches_{args.patch}")

    #train: class-balanced so the CNN sees plenty of carrots
    # val/ test: natural class mix, so scores reflect the real data.
    settings = {"train": (args.train_per_image, True),
                "val": (args.eval_per_image, False),
                "test":(args.eval_per_image, False)}
    
    for split, (per_image, balanced) in settings.items():
        data = extract_split(split, args.patch, per_image, balanced)
        save_split(split, data)
        n_crop = int(data["y"].sum())
        print(f"{split:5s}: {len(data['y']):6d} patches "
              f"(weed {len(data['y']) - n_crop}, crop {n_crop}) " 
              f"from {len(set(data['image_id'].tolist()))} images")
        if split == "train":
            save_preview(data)


if __name__ == "__main__":
    main()