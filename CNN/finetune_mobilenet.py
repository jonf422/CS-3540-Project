#pre trained CNN model MobileNetV2 (ImageNet weights) for crops vs weed on patch dataset.
# Chose this over ResNet18 because ResNet only no pretrained image net weights until you exceed ResNet50

#two stages:
# FROZEN base: only the new classification head is trained
# FINE TUNE: the top layers of the base are unfrozen and trained with a low learning rate.

#both stages are scored

import argparse
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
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

