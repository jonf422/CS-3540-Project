import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from scipy.special import expit

import random
from PIL import Image

LABELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transforms", "labels")
IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transforms", "images")

#builds one dataframe row per pixel: image id, quadrant, row, col, and class (0 soil, 1 weed, 2 crop).
def load_labels(labels_dir=LABELS_DIR, images_dir=IMAGES_DIR):
    frames = []
    for file_name in sorted(os.listdir(labels_dir)):
        if not file_name.endswith(".npy"):
            continue
        labels = np.load(os.path.join(labels_dir, file_name)) # shape (h, w)
        stem = os.path.splitext(file_name)[0]                  # e.g. 001_annotation_upper_left
        image_id, _, quadrant = stem.split("_", 2)             # "001", "annotation", "upper_left"
        img_path = os.path.join(images_dir, f"{image_id}_image_{quadrant}.png")
        rgb = np.array(Image.open(img_path).convert("RGB"))   # shape (h, w, 3), uint8
        h, w = labels.shape
        rows, cols = np.indices((h, w))
        frames.append(pd.DataFrame({
            "image_id": image_id,
            "quadrant": quadrant,
            "row": rows.ravel().astype(np.uint16),
            "col": cols.ravel().astype(np.uint16),
            "r": rgb[:,:,0].ravel(),
            "g": rgb[:,:,1].ravel(),
            "b": rgb[:,:,2].ravel(),
            "label": labels.ravel(),
        }))
    df = pd.concat(frames, ignore_index=True)
    df["image_id"] = df["image_id"].astype("category")
    df["quadrant"] = df["quadrant"].astype("category")
    return df

data = load_labels()
print(data.shape)
print(data)
print(data["label"].value_counts())

# sample pixels so the plot is readable (one image has hundreds of thousands)
sample = data.sample(n=20000, random_state=0)
soil = sample.loc[sample["label"] == 0]
plant = sample.loc[sample["label"] > 0]   # weed + crop

# 3D view of the full RGB space
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
ax.scatter(soil["r"], soil["g"], soil["b"], s=1, alpha=0.2, color="saddlebrown", label="soil")
ax.scatter(plant["r"], plant["g"], plant["b"], s=1, alpha=0.2, color="green", label="plant")
ax.set_xlabel("R"); ax.set_ylabel("G"); ax.set_zlabel("B")
ax.legend(markerscale=5)
plt.show()
