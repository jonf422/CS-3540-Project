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
def make_ds(X, y, batch, train = False, augment_on = True, seed = 42):
    ds = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
    if train:
        ds = ds.shuffle(min(len(X), 10000), seed = seed)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls = tf.data.AUTOTUNE)
    if train and augment_on:
        ds = ds.map(augment, num_parallel_calls = tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

#builds the crop vs weed model using pretrained MobileNetV2 with a new classification head
#returns the full model and the MobileNet V2 base so the base can be unfrozen later for fune-tuning
def build_model(patch, size):
    base = keras.applications.MobileNetV2(input_shape = (size, size, 3), include_top = False, weights = "imagenet")
    base.trainable = False

    inputs = keras.Input(shape = (patch, patch, 3))
    #patches are small, network wants bigger input
    x = layers.Resizing(size, size)(inputs) 
    #MobileNetV2's expected scaling: [-1, 1]
    x = layers.Rescaling(1.0 / 127.5, offset = -1.0)(x)
    #keeps BatchNorm in inference mode
    x = base(x, training = False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    #probability of crop
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs), base

#compiles model given the model and learning rate
def compile_model(model, lr):
    model.compile(optimizer = keras.optimizers.Adam(lr), loss = "binary_crossentropy", metrics = ["accuracy"])

#report that prints out confusion matrix, classification report, iou, and macro F1
def report(y_true, y_pred):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels = labels)
    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(f"            {CLASS_NAMES[0]:>6} {CLASS_NAMES[1]:>6}")
    for name, row in zip(CLASS_NAMES, cm):
        print(f" {name:6s}    {row[0]:6d} {row[1]:6d}")
    print()
    print(classification_report(y_true, y_pred, labels = labels, target_names = CLASS_NAMES, digits = 4, zero_division = 0))
    iou = jaccard_score(y_true, y_pred, labels = labels, average = None, zero_division = 0)
    print("IoU:", ", ".join(f"{n} {v:.4f}" for n, v in zip(CLASS_NAMES, iou)), f"mean {iou.mean():.4f}")
    print(f"Macro F1: {f1_score(y_true, y_pred, labels = labels, average = 'macro', zero_division = 0):.4f}")


#predicts on one split, prints evaluation report, and saves predicitions into a .npz file
def evaluate_and_save(model, patches_dir, split, batch, tag, title):
    X, y, image_id, row, col = load_split(patches_dir, split)
    prob = model.predict(make_ds(X, y, batch), verbose = 0).ravel()
    pred = (prob > 0.5).astype(int)
    print(f"\n===== {title} ({split}) =====")
    report(y, pred)
    os.makedirs(os.path.join(HERE, "predictions"), exist_ok = True)
    out = os.path.join(HERE, "predictions", f"{tag}_{split}.npz")
    #shared format for Jon's evaluation: 1 = weed, 2 = crop
    np.savez(out, image_id = image_id, row = row, col = col, pred = pred + 1, prob = prob)
    print(f"Saved predictions: {out}")


#creates two graphs and saves as an image at out_path
def save_curves(histories, switch_epoch, out_path):
    loss = sum((h.history["loss"] for h in histories), [])
    val_loss = sum((h.history["val_loss"] for h in histories), [])
    fig, ax = plt.subplots(figsize = (6, 3.5))
    ax.plot(loss, label = "train"); ax.plot(val_loss, label = "val")
    ax.axvline(switch_epoch, color = "gray", linestyle = "--", label = "start fine-tuning")
    ax.set_xlabel("epoch"); ax.set_title("loss"); ax.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=120)
    print(f"Saved {out_path}")

#counts how many parameters the model has
#returns trainable: the amount of weights that are unfrozen. and the total
def count_params(model):
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    return trainable, total

#runs whole pipeline from command line settings
#loads the patches, trains new head on the frozen MobileNetv2 and prints / saves predictions after each stage
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", type = int, default = 64, help = "patch size; reads CNN/patches_<patch>")
    parser.add_argument("--size", type = int, default = 96, help = "patches are resized to this before MobileNet (96, 128, 160, 192, 224 suit ImageNet weights)")
    parser.add_argument("--head-epochs", type = int, default = 15)
    parser.add_argument("--ft-epochs", type = int, default = 20)
    parser.add_argument("--unfreeze", type = int, default = 30, help = "how many top laters of the base to fine-tune")
    parser.add_argument("--batch", type = int, default = 64)
    parser.add_argument("--split", choices = ["val", "test"], default = "val")
    parser.add_argument("--no-augment", action = "store_true")
    parser.add_argument("--seed", type = int, default = 42)
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)
    patches_dir = os.path.join(HERE, f"patches_{args.patch}")
    tag = f"mobilenetv2_p{args.patch}_s{args.size}"

    if args.split == "test":
        print("NOTE: the test split is for ONE final run. DO NOT tune on it.\n")

    Xtr, ytr, *_ = load_split(patches_dir, "train")
    Xva, yva, *_ = load_split(patches_dir, "val")
    print(f"train {Xtr.shape}, val {Xva.shape}")

    train_ds = make_ds(Xtr, ytr, args.batch, train = True, augment_on = not args.no_augment, seed = args.seed)
    val_ds = make_ds(Xva, yva, args.batch)
    stop = lambda: keras.callbacks.EarlyStopping(monitor = "val_loss", patience = 5, restore_best_weights = True)

    model, base = build_model(args.patch, args.size)
    t0 = time.time()

    # Stage 1: frozen base, train the head only.

    compile_model(model, 1e-3)
    tr, tot = count_params(model)
    print(f"\nStage 1 (frozen base): {tr:,} trainable of {tot:,} total parameters")
    h1 = model.fit(train_ds, validation_data = val_ds, epochs = args.head_epochs, callbacks = [stop()], verbose = 2)
    evaluate_and_save(model, patches_dir, args.split, args.batch, tag + "_frozen", "frozen base")

    # Stage 2: unfreeze top layers, low learning rate
    base.trainable = True
    for layer in base.layers[:-args.unfreeze]:
        layer.trainable = False
    #keeps BatchNorm statistics fixed
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    #must recompile after changing trainable
    compile_model(model, 1e-5)
    tr, tot = count_params(model)
    print(f"\nStage 2 (fine-tune top {args.unfreeze} layers): {tr:,} trainable of {tot:,} total parameters")
    h2 = model.fit(train_ds, validation_data = val_ds, epochs = args.ft_epochs, callbacks = [stop()], verbose = 2)
    evaluate_and_save(model, patches_dir, args.split, args.batch, tag + "_finetuned", "fine-tuned")

    print(f"\nTotal training time: {(time.time() - t0) / 60:.1f} minutes")
    save_curves([h1, h2], len(h1.history["loss"]), os.path.join(HERE, f"{tag}_curves.png"))
    model.save(os.path.join(HERE, f"{tag}.keras"))


if __name__ == "__main__":
    main()