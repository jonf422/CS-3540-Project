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
from sklearn.metrics import (classification_report, confusion_matrix, jaccard_score, f1_score,
                             accuracy_score, balanced_accuracy_score, matthews_corrcoef,
                             cohen_kappa_score, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, ConfusionMatrixDisplay)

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

#prints precision / recall / f1 per class, per class IoU, and summary metrics, then saves
#confusion matrix plots (counts and row normalized) and ROC / precision-recall curves.
#prob is the predicted probability of crop (class 1), used for the threshold-free metrics.
#returns a dict of the summary metrics.
def report(y_true, y_pred, prob, out_prefix, title):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels = labels)
    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(f"        {CLASS_NAMES[0]:>8} {CLASS_NAMES[1]:>8}")
    for name, r in zip(CLASS_NAMES, cm):
        print(f"{name:6s}  {r[0]:8d} {r[1]:8d}")
    print()
    print(classification_report(y_true, y_pred, labels = labels, target_names = CLASS_NAMES, digits = 4, zero_division = 0))

    iou = jaccard_score(y_true, y_pred, labels = labels, average = None, zero_division = 0)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro F1": f1_score(y_true, y_pred, labels = labels, average = "macro", zero_division = 0),
        "IoU weed": iou[0],
        "IoU crop": iou[1],
        "mean IoU": iou.mean(),
        "sensitivity (crop recall)": tp / (tp + fn) if tp + fn else 0.0,
        "specificity (weed recall)": tn / (tn + fp) if tn + fp else 0.0,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Cohen kappa": cohen_kappa_score(y_true, y_pred),
    }
    #auc / average precision need both classes present
    if len(np.unique(y_true)) == 2:
        metrics["ROC AUC"] = roc_auc_score(y_true, prob)
        metrics["average precision (PR AUC)"] = average_precision_score(y_true, prob)
    width = max(len(k) for k in metrics)
    for k, v in metrics.items():
        print(f"{k:<{width}}  {v:.4f}")

    #confusion matrix: raw counts and row normalized (each row shows where that class's patches went)
    fig, ax = plt.subplots(1, 2, figsize = (10, 4))
    ConfusionMatrixDisplay(cm, display_labels = CLASS_NAMES).plot(ax = ax[0], cmap = "Blues", values_format = "d", colorbar = False)
    ax[0].set_title("counts")
    ConfusionMatrixDisplay(cm / cm.sum(axis = 1, keepdims = True), display_labels = CLASS_NAMES).plot(
        ax = ax[1], cmap = "Blues", values_format = ".2f", colorbar = False)
    ax[1].set_title("row normalized")
    fig.suptitle(f"{title} confusion matrix")
    plt.tight_layout()
    path = f"{out_prefix}_confusion.png"
    plt.savefig(path, dpi = 120); plt.close(fig)
    print(f"Saved {path}")

    #roc and precision-recall curves (crop = positive class)
    if "ROC AUC" in metrics:
        fig, ax = plt.subplots(1, 2, figsize = (10, 4))
        fpr, tpr, _ = roc_curve(y_true, prob)
        ax[0].plot(fpr, tpr, label = f"AUC {metrics['ROC AUC']:.3f}")
        ax[0].plot([0, 1], [0, 1], "k--", lw = 0.8)
        ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
        ax[0].set_title("ROC"); ax[0].legend()
        precision, recall, _ = precision_recall_curve(y_true, prob)
        ax[1].plot(recall, precision, label = f"AP {metrics['average precision (PR AUC)']:.3f}")
        ax[1].axhline(np.mean(y_true), color = "k", ls = "--", lw = 0.8)
        ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
        ax[1].set_title("precision-recall (crop)"); ax[1].legend()
        fig.suptitle(title)
        plt.tight_layout()
        path = f"{out_prefix}_roc_pr.png"
        plt.savefig(path, dpi = 120); plt.close(fig)
        print(f"Saved {path}")

    return metrics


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
    parser.add_argument("--eval-only", action = "store_true", help = "skip training; load the saved .keras model and evaluate")
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)
    patches_dir = os.path.join(HERE, f"patches_{args.patch}")
    tag = f"cnn_scratch_p{args.patch}" + ("_noaug" if args.no_augment else "")

    if args.split == "test":
        print("NOTE: the test split is for ONE final run. Don't tune on it. \n")

    model_path = os.path.join(HERE, f"{tag}.keras")
    if args.eval_only:
        model = keras.models.load_model(model_path)
        print(f"Loaded {model_path}")
    else:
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
        model.save(model_path)

    #evaluate the chosen split

    X, y, image_id, row, col = load_split(patches_dir, args.split)
    prob = model.predict(make_ds(X, y, args.batch), verbose = 0).ravel()
    pred = (prob > 0.5).astype(int)
    print(f"\n===== {args.split} =====")
    report(y, pred, prob, os.path.join(HERE, f"{tag}_{args.split}"), f"{tag} ({args.split})")

    #prediction in format for jons evaluation: 1 = weed, 2 = crop

    os.makedirs(os.path.join(HERE, "predictions"), exist_ok=True)
    out = os.path.join(HERE, "predictions", f"{tag}_{args.split}.npz")
    np.savez(out, image_id = image_id, row = row, col = col, pred = pred + 1, prob = prob)
    print(f"Saved predictions: {out}")


if __name__ == "__main__":
    main()
