import os
import sys

import numpy as np
from PIL import Image
from rf_features import extract_features

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pixel_annotations import png_to_labels

DATA_DIR = os.path.join(ROOT, "data")
PATCH_DIR = os.path.join(ROOT, "CNN", "patches_32")
CACHE_DIR = os.path.join(HERE, "cache")

WEED_LABEL, CROP_LABEL = 1, 2
CLASS_NAMES = ["weed", "crop"]
PER_CLASS = 2000
SEED = 42

# gets image id list for split
def load_ids(split):

    with open(os.path.join(ROOT, f"{split}.txt")) as f:

        return [line.strip() for line in f if line.strip()]

# gets the annotations
def load_labels(id_):

    return png_to_labels(os.path.join(DATA_DIR, "annotations", f"{id_}_annotation.png"))

# loads in an image with its labels and mask
def load_image(id_):

    img = np.array(Image.open(os.path.join(DATA_DIR, "images", f"{id_}_image.png")).convert("RGB"))
    labels = load_labels(id_)
    plant = ~np.array(Image.open(os.path.join(DATA_DIR, "masks", f"{id_}_mask.png"))).astype(bool)

    return img, labels, plant

# saves the pixels for each image in a data split
def get_positions(split):

    positions = []

    if split == "train":

        for id_ in load_ids(split):

            labels = load_labels(id_)
            rng = np.random.default_rng([SEED, int(id_)])
            picked = []

            for label in (WEED_LABEL, CROP_LABEL):

                where = np.argwhere(labels == label)
                picked.append(where[rng.choice(len(where), min(PER_CLASS, len(where)), replace = False)])

            picked = np.concatenate(picked)
            positions.append((id_, picked[:, 0], picked[:, 1]))

        return positions

    #val and test
    d = np.load(os.path.join(PATCH_DIR, f"{split}.npz"))

    for id_ in load_ids(split):

        keep = d["image_id"] == int(id_)
        positions.append((id_, d["row"][keep], d["col"][keep]))

    return positions

# creates a table of the pixels and extracts all of their features to train the decision tree on
def build_table(split, extract_features, rebuild = False):

    path = os.path.join(CACHE_DIR, f"{split}.npz")

    if os.path.exists(path) and not rebuild:

        d = np.load(path)

        return d["X"], d["y"], d["image_id"], d["row"], d["col"], list(d["feature_names"])

    X, y, ids, rows, cols = [], [], [], [], []

    for id_, r, c in get_positions(split):

        img, labels, plant = load_image(id_)

        feats, names = extract_features(img, plant)
        X.append(feats[r, c])
        del feats

        y.append((labels[r, c] == CROP_LABEL).astype(np.int64))
        ids.append(np.full(len(r), int(id_)))
        rows.append(r); cols.append(c)

    X = np.concatenate(X).astype(np.float32)
    y, ids = np.concatenate(y), np.concatenate(ids)
    rows, cols = np.concatenate(rows), np.concatenate(cols)

    os.makedirs(CACHE_DIR, exist_ok = True)
    np.savez(path, X = X, y = y, image_id = ids, row = rows, col = cols, feature_names = names)

    return X, y, ids, rows, cols, names

# run this file to rebuild tables and extract features again
if __name__ == "__main__":

    for split in ["train", "val", "test"]:

        build_table(split, extract_features, rebuild = True)
