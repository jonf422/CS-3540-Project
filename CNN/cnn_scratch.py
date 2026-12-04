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
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(32, activation = "relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation = "sigmoid") # probability of a crop
    ])
    model.compile(optimizer = keras.optimizers.Adam(1e-3),
                  loss = "binary_crossentropy", metrics = ["accuracy"])
    return model

#prints out results including IoU, mean, and Macro F1
def report(y_true, y_pred):
    labels = [0, 1]
    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(f"            {CLASS_NAMES[0]:>6} {CLASS_NAMES[1]:>6}")
    cm = confusion_matrix(y_true, y_pred, labels = labels)
    for name, row in zip(CLASS_NAMES, cm):
        print(f" {name:6s}  {row[0]:6d} {row[1]:6d}")
    print()
    print(classification_report(y_true, y_pred, labels = labels, target_names=CLASS_NAMES, digits = 4, zero_division = 0))
    iou = jaccard_score(y_true, y_pred, labels = labels, average = None, zero_division = 0)
    print("IoU:", ", ".join(f"{n} {v:.4f}" for n, v in zip(CLASS_NAMES, iou)), f"mean {iou.mean():.4f}")
    print(f"Macro F1: {f1_score(y_true, y_pred, labels = labels, average = 'macro', zero_division = 0):.4f}")


#creates two graphs and saves as an image at out_path
def save_curves(history, out_path):
    fig, ax = plt.subplots(1, 2, figsize = (10, 3.5))
    ax[0].plot(history.history["loss"], label = "train");
    ax[0].plot(history.history["val_loss"], label = "val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label = "train");
    ax[1].plot(history.history["val_accuracy"], label="val")
    ax[1].set_title("accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(out_path, dpi = 120)
    print(f"Saved {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", type = int, default = 32, help = "patch size; reads CNN/patches_<patch>")
    parser.add_argument("--epochs", type = int, default = 40)
    parser.add_argument("--batch", type = int, default = 64)
    parser.add_argument("--split", choices = ["val", "test"], default="val")
    parser.add_argument("--no-augment", action = "store_true")
    parser.add_argument("--seed", type = int, default = 42)
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)
    patches_dir = os.path.join(HERE, f"patches_{args.patch}")
    tag = f"cnn_scratch_p{args.patch}" + ("_noaug" if args.no_augment else "")

    if args.split == "test":
        print("NOTE: the test split is for ONE final run. Don't tune on it. \n")

    Xtr, ytr, *_ = load_split(patches_dir, "train")
    Xva, yva, *_ = load_split(patches_dir, "val")
    print(f"train {Xtr.shape}, val {Xva.shape}, patch {args.patch}")

    model = build_model(args.patch)
    model.summary()

    history = model.fit(
        make_ds(Xtr, ytr, args.batch, train = True, augment_on= not args.no_augment, seed = args.seed),
        validation_data = make_ds(Xva, yva, args.batch),
        epochs = args.epochs,
        callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience= 6, restore_best_weights = True)],
          verbose = 2
    )
    save_curves(history, os.path.join(HERE, f"{tag}_curves.png"))
    model.save(os.path.join(HERE, f"{tag}.keras"))

    #evaluate the chosen split

    X, y, image_id, row, col = load_split(patches_dir, args.split)
    prob = model.predict(make_ds(X, y, args.batch), verbose = 0).ravel()
    pred = (prob > 0.5).astype(int)
    print(f"\n===== {args.split} =====")
    report(y, pred)

    #prediction in format for jons evaluation: 1 = weed, 2 = crop

    os.makedirs(os.path.join(HERE, "predictions"), exist_ok=True)
    out = os.path.join(HERE, "predictions", f"{tag}_{args.split}.npz")
    np.savez(out, image_id = image_id, row = row, col = col, pred = pred + 1, prob = prob)
    print(f"Saved predictions: {out}")


if __name__ == "__main__":
    main()
