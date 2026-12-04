#small CNN trained from scratch for carrot vs weed on the patch dataset.

# 0 = weed, 1 = crop (carrot)

import argparse
import os

import numpy as np
import tensorflow as tensorflow
from tensorflow import keras
layers = keras.layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, jaccard_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = ["weed", "crop"]

