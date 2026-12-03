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
OUT_DIR = os.path.join(HERE, "patches")

WEED_LABEL, CROP_LABEL = 1, 2
SEED = 42

#returns a list of strings that are image IDs from one of the split files
def load_ids(split):
    with open(os.path.join(ROOT, f"{split}.txt")) as f:
        return [line.strip() for line in f if line.strip()]