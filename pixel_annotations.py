#takes the annotation images and classify them as:
# green as a 1, red as a 2, and then black as a 0.
#creates files of numpy arrays that determines each pixel as one of these classifications.
from PIL import Image
import numpy as np
import os

SRC = "transforms/annotations"
DST = "transforms/labels"

SOIL, WEED, CROP = 0, 1, 2

COLOR_TO_CLASS = {
    (255, 0, 0): WEED, # red
    (0, 255, 0): CROP, # green
}

#returns a 2 dimensional list of 0, 1, or 2 for every pixel in an image.
def png_to_labels(path):
    arr = np.array(Image.open(path).convert("RGB")) # shape (h, w, 3)
    labels = np.full(arr.shape[:2], SOIL, dtype=np.uint8) # (h, w), starts as soil
    known = np.zeros(arr.shape[:2], dtype=bool)
    #known = known OR (arr == [0, 0, 0]).all(axis=2) 
    known |= (arr == [0, 0, 0]).all(axis=2) # black counts as soil
    for color, cls in COLOR_TO_CLASS.items():
        m = (arr == color).all(axis=2)
        labels[m] = cls
        known |= m
    if not known.all():
        print(f"WARNING {os.path.basename(path)}: {(~known).sum()} pixels with unexpected colors")
    return labels

def main():
    os.makedirs(DST, exist_ok=True)
    for file_name in sorted(os.listdir(SRC)):
        if not file_name.endswith(".png"):
            continue
        labels = png_to_labels(os.path.join(SRC, file_name))
        stem = os.path.splitext(file_name)[0]              # strips ".png"
        np.save(os.path.join(DST, stem + ".npy"), labels)  # e.g. 001_annotation_upper_left.npy

if __name__ == "__main__":
    main()
    import numpy as np

    a = np.load("transforms/labels/001_annotation_lower_left.npy")
    print(a.shape)                              # about (483, 648)
    print(a.dtype)                              # uint8
    print(np.unique(a, return_counts=True))     # which classes exist and how many pixels of each
    print(a[:5, :10])                           # top-left corner of the grid

#if you want to look inside the files:
#NOTE change image to whatever one you want in code below
"""
import numpy as np

a = np.load("transforms/labels/001_annotation_upper_left.npy")
print(a.shape)                              # about (483, 648)
print(a.dtype)                              # uint8
print(np.unique(a, return_counts=True))     # which classes exist and how many pixels of each
print(a[:5, :10])                           # top-left corner of the grid
"""