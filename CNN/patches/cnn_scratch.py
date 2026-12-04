#small CNN trained from scratch for carrot vs weed on the patch dataset.

# 0 = weed, 1 = crop (carrot)

import argparse
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras
layers = keras.layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, jaccard_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = ["weed", "crop"]

#loads one ds split from a npz file
def load_split(patches_dir, split):
    d = np.load(os.path.join(patches_dir, f"{split}.npz"))
    return d["X"], d["y"], d["image_id"], d["row"], d["col"]

#prepares pixel values for CNN
#converts x to floating point num and between a val of 0 and 1
def to_float(x, y):
    return tf.cast(x, tf.float32)  / 255.0, y



