import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from scipy.special import expit

from PIL import Image
#pixel_annotations.py lives in the project root, shared with the other models
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)
sys.path.insert(0, BASE_DIR)
from pixel_annotations import png_to_labels

ANNOTATIONS_DIR = os.path.join(BASE_DIR, "data", "annotations")
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")

#################### LOADING AND SPLITTING DATA ##################################
#a column of n copies of value stored as category codes instead of n python strings.
#every frame shares the same categories so pd.concat keeps the column categorical.
def repeat_category(value, categories, n):
    codes = np.full(n, categories.index(value), dtype=np.int16)
    return pd.Categorical.from_codes(codes, categories=categories)

#builds a dataframe with one row per pixel from a label grid and its matching image.
def pixels_to_frame(labels, img_path, image_id, categories):
    rgb = np.array(Image.open(img_path).convert("RGB"))   # shape (h, w, 3), uint8
    h, w = labels.shape
    n = h * w
    rows, cols = np.indices((h, w), dtype=np.uint16)
    return pd.DataFrame({
        "image_id": repeat_category(image_id, categories, n),
        "row": rows.ravel(),
        "col": cols.ravel(),
        "r": rgb[:,:,0].ravel(),
        "g": rgb[:,:,1].ravel(),
        "b": rgb[:,:,2].ravel(),
        "label": labels.ravel().astype(np.uint8),
    })

#builds one dataframe row per pixel of the full size images: image id, row, col, rgb, and class (0 soil, 1 weed, 2 crop).
#the quadrant tiles in transforms/ are exact crops of these, so they aren't loaded here (they're kept for
#later bounding box / segmentation work).
def load_labels(annotations_dir=ANNOTATIONS_DIR, images_dir=IMAGES_DIR):
    #collect every file first so the image id categories are known before any frame is built
    jobs = []   # (label_path, img_path, image_id)
    for file_name in sorted(os.listdir(annotations_dir)):
        if not file_name.endswith(".png"):
            continue
        image_id = file_name.split("_")[0]                     # "001"
        img_path = os.path.join(images_dir, f"{image_id}_image.png")
        jobs.append((os.path.join(annotations_dir, file_name), img_path, image_id))

    categories = sorted({j[2] for j in jobs})
    frames = [pixels_to_frame(png_to_labels(label_path), img_path, image_id, categories)
              for label_path, img_path, image_id in jobs]
    return pd.concat(frames, ignore_index=True)

#reads the image ids for a split ("train", "val", "test") written by split_data.py
def load_ids(split):
    with open(os.path.join(BASE_DIR, f"{split}.txt")) as f:
        return [line.strip() for line in f if line.strip()]

#tags every row with its split. splitting by image_id keeps every pixel of an image
#in the same split, so pixels from one photo never show up in both training and testing.
def add_split(df):
    id_to_split = {i: s for s in ["train", "val", "test"] for i in load_ids(s)}
    df["split"] = df["image_id"].astype(str).map(id_to_split).astype("category")
    return df
#################### END LOADING AND SPLITTING DATA ##################################

###################### DATA VISUALIZATION ############################################
#3D scatter of a random sample of pixels in RGB space, soil vs plant (weed + crop).
#samples so the plot is readable (one image has hundreds of thousands of pixels).
def plot_rgb_sample(df, n=20000, random_state=0):
    sample = df.sample(n=min(n, len(df)), random_state=random_state)
    soil = sample.loc[sample["label"] == 0]
    plant = sample.loc[sample["label"] > 0]   # weed + crop

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(soil["r"], soil["g"], soil["b"], s=1, alpha=0.2, color="saddlebrown", label="soil")
    ax.scatter(plant["r"], plant["g"], plant["b"], s=1, alpha=0.2, color="green", label="plant")
    ax.set_xlabel("R"); ax.set_ylabel("G"); ax.set_zlabel("B")
    ax.legend(markerscale=5)
    plt.show()
##################### END DATA VISUALIZATION #############################################

###################### LOGISTIC REGRESSION ###########################################
FEATURES = ["r", "g", "b"]
CLASSES = [0, 1]
CLASS_NAMES = ["soil", "plant"]

#pulls the rgb features and labels for one split.
#n samples pixels at random so training on millions of pixels stays fast.
#labels are collapsed to binary: 0 soil, 1 plant (weed + crop).
def get_xy(df, split, n=None, random_state=0):
    part = df[df["split"] == split]
    if n is not None and n < len(part):
        part = part.sample(n=n, random_state=random_state)
    y = (part["label"].to_numpy() > 0).astype(np.uint8)
    return part[FEATURES].to_numpy(dtype=np.float32), y

#scales rgb to [0, 1], optionally adds polynomial terms (r*g, r^2, ...), then fits a
#binary logistic regression. class_weight="balanced" stops soil from dominating.
class PixelLogReg:
    def __init__(self, degree=1, C=1.0, class_weight="balanced"):
        self.degree = degree
        self.scaler = MinMaxScaler()
        self.poly = PolynomialFeatures(degree=degree, include_bias=False)
        self.model = LogisticRegression(C=C, class_weight=class_weight, max_iter=1000)

    def transform(self, X, fit=False):
        if fit:
            return self.poly.fit_transform(self.scaler.fit_transform(X))
        return self.poly.transform(self.scaler.transform(X))

    def fit(self, X, y):
        self.model.fit(self.transform(X, fit=True), y)
        return self

    #predicts in chunks so a whole split of pixels doesn't need to fit in memory at once
    def predict(self, X, chunk=1_000_000):
        return np.concatenate([self.model.predict(self.transform(X[i:i + chunk]))
                               for i in range(0, len(X), chunk)])

#intersection over union per class, the standard segmentation metric
def iou_per_class(cm):
    tp = np.diag(cm)
    return tp / (cm.sum(axis=0) + cm.sum(axis=1) - tp)

#computes accuracy, macro f1, per class iou + mean iou, and the confusion matrix
def evaluate(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    iou = iou_per_class(cm)
    report = classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASS_NAMES,
                                   digits=4, zero_division=0, output_dict=True)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "iou": dict(zip(CLASS_NAMES, iou)),
        "mean_iou": np.nanmean(iou),
        "confusion_matrix": cm,
        "report": classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASS_NAMES,
                                        digits=4, zero_division=0),
    }

def print_metrics(name, m):
    print(f"\n===== {name} =====")
    print(f"accuracy: {m['accuracy']:.4f}   macro f1: {m['macro_f1']:.4f}   mean iou: {m['mean_iou']:.4f}")
    print("iou:", ", ".join(f"{k} {v:.4f}" for k, v in m["iou"].items()))
    print(m["report"])
    print("confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(m["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES))

#row normalized confusion matrix, so each row shows where that class's pixels went
def plot_confusion_matrix(cm, title="Confusion matrix"):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()
##################### END LOGISTIC REGRESSION #############################################


if __name__ == "__main__":
    data = add_split(load_labels())
    print(data.shape)
    print(data["label"].value_counts())
    print(data.groupby("split", observed=True).size())
    #plot_rgb_sample(data)
    
    X_train, y_train = get_xy(data, "train", n=2_000_000)
    X_val,   y_val   = get_xy(data, "val")
    X_test,  y_test  = get_xy(data, "test")
    print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)

    #pick the polynomial degree with the best macro f1 on the validation set
    results = {}
    for degree in range(1, 6):
        model = PixelLogReg(degree=degree).fit(X_train, y_train)
        results[degree] = (model, evaluate(y_val, model.predict(X_val)))
        print_metrics(f"validation, degree {degree}", results[degree][1])

    best_degree = max(results, key=lambda d: results[d][1]["macro_f1"])
    best_model = results[best_degree][0]
    print(f"\nbest degree on validation: {best_degree}")

    #test set is only touched once, with the chosen model
    test_metrics = evaluate(y_test, best_model.predict(X_test))
    print_metrics(f"test, degree {best_degree}", test_metrics)
    plot_confusion_matrix(test_metrics["confusion_matrix"], f"Test confusion matrix (degree {best_degree})")
    


