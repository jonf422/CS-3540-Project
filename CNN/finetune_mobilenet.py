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

#randomly changes image patch to give CNN more variety during training
def augment(x, y):
    #training data only, pixel vals are still 0 - 255, model rescales itself.
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.rot90(x, k = tf.random.uniform([], 0, 4, dtype = tf.int32))
    x = tf.image.random_brightness(x, 25)
    return tf.clip_by_value(x, 0.0, 255.0), y

#returns DS with (image, label) pairs and applies helper functions.
def make_ds(X, y, batch, train = False, augment_on = True, seed = 42)
    ds = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
    if train:
        ds = ds.shuffle(min(len(X), 10000), seed = seed)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls = tf.data.AUTOTUNE)
    if train and augment_on:
        ds = ds.map(augment, num_parallel_calls = tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

