#shared code for the per pixel logistic regression scripts (log_reg_binary.py, log_reg_multiclass.py).
#each pixel is classified from its rgb color alone.
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             jaccard_score, ConfusionMatrixDisplay)

#pixel_annotations.py lives in the project root, shared with the other models
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)
sys.path.insert(0, BASE_DIR)
from pixel_annotations import png_to_labels

DATA_DIR = os.path.join(BASE_DIR, "data")

#################### LOADING DATA ##################################
#reads the image ids for a split ("train", "val", "test") written by split_data.py
def load_ids(split):
    with open(os.path.join(BASE_DIR, f"{split}.txt")) as f:
        return [line.strip() for line in f if line.strip()]

#loads every pixel of the full size images in one split: X is rgb (n, 3), y is the class (0 soil, 1 weed, 2 crop).
#splitting by image keeps every pixel of a photo in the same split, so none show up in both training and testing.
#n samples pixels at random so training on millions of pixels stays fast.
#binary=True collapses weed and crop into a single plant class (1).
def load_split(split, n=None, binary=True, seed=0):
    X, y = [], []
    for image_id in load_ids(split):
        rgb = Image.open(os.path.join(DATA_DIR, "images", f"{image_id}_image.png")).convert("RGB")
        X.append(np.array(rgb).reshape(-1, 3))
        y.append(png_to_labels(os.path.join(DATA_DIR, "annotations", f"{image_id}_annotation.png")).ravel())
    X, y = np.concatenate(X), np.concatenate(y)
    if n is not None and n < len(y):
        keep = np.random.default_rng(seed).choice(len(y), size=n, replace=False)
        X, y = X[keep], y[keep]
    if binary:
        y = (y > 0).astype(np.uint8)
    return X.astype(np.float32), y
#################### END LOADING DATA ##################################

###################### DATA VISUALIZATION ############################################
#3D scatter of a random sample of pixels in RGB space, soil vs plant (weed + crop).
#samples so the plot is readable (one image has over a million pixels).
def plot_rgb_sample(X, y, n=20000, seed=0):
    keep = np.random.default_rng(seed).choice(len(y), size=min(n, len(y)), replace=False)
    X, y = X[keep], y[keep]
    ax = plt.figure(figsize=(7, 7)).add_subplot(projection="3d")
    for mask, color, name in [(y == 0, "saddlebrown", "soil"), (y > 0, "green", "plant")]:
        ax.scatter(*X[mask].T, s=1, alpha=0.2, color=color, label=name)
    ax.set_xlabel("R"); ax.set_ylabel("G"); ax.set_zlabel("B")
    ax.legend(markerscale=5)
    plt.show()
##################### END DATA VISUALIZATION #############################################

###################### LOGISTIC REGRESSION ###########################################
#scales rgb to [0, 1], adds polynomial terms (r*g, r^2, ...), then fits a logistic regression
#(binary or multinomial, depending on the labels). class_weight="balanced" stops soil from dominating.
def make_model(degree, C=1.0):
    return make_pipeline(MinMaxScaler(),
                         PolynomialFeatures(degree=degree, include_bias=False),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=1000))

#predicts in chunks so a whole split of pixels doesn't need to fit in memory at once
def predict(model, X, chunk=1_000_000):
    return np.concatenate([model.predict(X[i:i + chunk]) for i in range(0, len(X), chunk)])

#prints precision / recall / f1 / accuracy, per class iou (the standard segmentation metric),
#and the confusion matrix. returns macro f1 (used to pick the model) and the confusion matrix.
def evaluate(name, y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    iou = jaccard_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(f"\n===== {name} =====")
    print(classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                digits=4, zero_division=0))
    print("iou:", ", ".join(f"{c} {v:.4f}" for c, v in zip(class_names, iou)), f"  mean {iou.mean():.4f}")
    print("confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=class_names, columns=class_names))
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), cm

#fits one model per polynomial degree, picks the degree with the best macro f1 on the validation set,
#then scores the test set once with the chosen model.
def run(class_names, n_train=None, binary=False, degrees=range(1, 6)):
    X_train, y_train = load_split("train", n=n_train, binary=binary)
    X_val,   y_val   = load_split("val", binary=binary)
    X_test,  y_test  = load_split("test", binary=binary)
    print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)
    #plot_rgb_sample(X_train, y_train)

    best_f1, best_degree, best_model = -1, None, None
    for degree in degrees:
        model = make_model(degree).fit(X_train, y_train)
        f1, _ = evaluate(f"validation, degree {degree}", y_val, predict(model, X_val), class_names)
        if f1 > best_f1:
            best_f1, best_degree, best_model = f1, degree, model
    print(f"\nbest degree on validation: {best_degree}")

    #test set is only touched once, with the chosen model
    _, cm = evaluate(f"test, degree {best_degree}", y_test, predict(best_model, X_test), class_names)
    #row normalized, so each row shows where that class's pixels went
    ConfusionMatrixDisplay(cm / cm.sum(axis=1, keepdims=True), display_labels=class_names).plot(
        cmap="Blues", values_format=".2f")
    plt.title(f"Test confusion matrix (degree {best_degree})")
    plt.tight_layout()
    plt.show()
##################### END LOGISTIC REGRESSION #############################################

if __name__ == "__main__":
    binary = False

    if binary:
        run(["soil", "plant"], n_train=2_000_000, binary=True)
    else:
        run(["soil", "weed", "crop"], n_train=500_000, binary=False)

