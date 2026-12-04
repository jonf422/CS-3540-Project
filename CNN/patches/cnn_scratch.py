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

#randomly changes image patch to give CNN more variety during training
#TRAINING DATA ONLY
def augment(x, y):
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.rot90(x, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    x = tf.image.random_brightness(x, 0.1)
    return tf.clip_by_value(x, 0.0, 1.0), y

#returns DS with (image, label) pairs and applies helper functions.
def make_ds(X, y, batch, train = False, augment_on = True, seed = 42):
    ds = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
    if train:
        ds = ds.shuffle(min(len(X), 10000), seed = seed)
    ds = ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
    if train and augment_on:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

#CNN has 3 convolutional layers with 16, 32, and 64 filters.
# has two dense layers with 32 and 1 neurons.
def build_model(patch):
    model = keras.Sequential([
        layers.Input(shape=(patch, patch, 3)),
        layers.Conv2D(16, 3, padding = "same", activation = "relu"), # replaces negative vals to 0
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding = "same", activation = "relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding = "same", activation = "relu"),
        layers.MaxPooling2D()
        layers.GlobalAveragePooling2D()
        layers.Dense(32, activation = "relu")
        layers.Dropout(0.3)
        layers.Dense(1, activation = "sigmoid") # probability of a crop
    ])
    model.compile(optimer = keras.optimizers.Adam(1e-3),
                  loss = "binary_crossentropy", metrics = ["accuracy"])
    return model