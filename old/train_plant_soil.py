# train_plant_soil.py
# Stage 1: logistic regression, plant (1) vs. soil (0), one pixel at a time.
# Run from the repo root (same folder as train.txt, val.txt, test.txt).
#
#   python train_plant_soil.py --features rgb      # baseline: R, G, B only
#   python train_plant_soil.py --features all      # adds HSV + chromatic ratios
#
# Tune on the validation set. Only run --split test ONCE, at the very end.

import argparse
import numpy as np
import cv2 as cv
import matplotlib
matplotlib.use("Agg")  # save figures to a file instead of opening a window
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

QUADS = ["upper_left", "upper_right", "lower_left", "lower_right"]
SEED = 42


def load_ids(split):
    with open(f"{split}.txt") as f:
        return [line.strip() for line in f if line.strip()]


def features(img_bgr, kind):
    """Turn an image tile (h, w, 3) into a table with one row per pixel."""
    rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB).astype(np.float32) / 255
    if kind == "rgb":
        return rgb.reshape(-1, 3)
    hsv = cv.cvtColor(img_bgr, cv.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] /= 180
    hsv[..., 1:] /= 255
    chroma = rgb / (rgb.sum(axis=2, keepdims=True) + 1e-6)  # r/(r+g+b), etc.
    return np.concatenate([rgb, hsv, chroma], axis=2).reshape(-1, 9)


def load_tile(id_, q):
    img = cv.imread(f"transforms/images/{id_}_image_{q}.png")
    mask = cv.imread(f"transforms/masks/{id_}_mask_{q}.png", cv.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise FileNotFoundError(f"Missing tile for {id_} {q}")
    return img, (mask > 127).astype(np.uint8)  # 1 = plant, 0 = soil


def build_training_set(split, kind, n_per_tile):
    rng = np.random.default_rng(SEED)
    X, y = [], []
    for id_ in load_ids(split):
        for q in QUADS:
            img, lab = load_tile(id_, q)
            f, lab = features(img, kind), lab.reshape(-1)
            idx = rng.choice(len(lab), n_per_tile, replace=False)
            X.append(f[idx])
            y.append(lab[idx])
    return np.vstack(X), np.concatenate(y)


def evaluate(model, split, kind):
    """Predict EVERY pixel of every tile in the split, tile by tile,
    and accumulate confusion-matrix counts (keeps memory low)."""
    tp = fp = fn = tn = 0
    for id_ in load_ids(split):
        for q in QUADS:
            img, lab = load_tile(id_, q)
            pred = model.predict(features(img, kind))
            lab = lab.reshape(-1)
            tp += int(((pred == 1) & (lab == 1)).sum())
            fp += int(((pred == 1) & (lab == 0)).sum())
            fn += int(((pred == 0) & (lab == 1)).sum())
            tn += int(((pred == 0) & (lab == 0)).sum())
    return tp, fp, fn, tn


def report(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    total = tp + fp + fn + tn
    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(f"             soil      plant")
    print(f"  soil   {tn:>10} {fp:>10}")
    print(f"  plant  {fn:>10} {tp:>10}")
    print(f"\nPlant pixels are {(tp + fn) / total:.1%} of all pixels")
    print(f"Accuracy  : {(tp + tn) / total:.4f}   (misleading if soil dominates)")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1        : {f1:.4f}")
    print(f"Plant IoU : {iou:.4f}")


def save_picture(model, split, kind, out_path):
    """Photo | true mask | predicted mask for the first tile of the split."""
    id_ = load_ids(split)[0]
    img, lab = load_tile(id_, QUADS[0])
    pred = model.predict(features(img, kind)).reshape(lab.shape)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB)); ax[0].set_title(f"photo ({id_} {QUADS[0]})")
    ax[1].imshow(lab, cmap="gray", vmin=0, vmax=1);   ax[1].set_title("true mask")
    ax[2].imshow(pred, cmap="gray", vmin=0, vmax=1);  ax[2].set_title(f"predicted ({kind})")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"Saved picture: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["rgb", "all"], default="rgb")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n-per-tile", type=int, default=5000)
    parser.add_argument("--no-balance", action="store_true",
                        help="turn off class_weight='balanced'")
    args = parser.parse_args()

    if args.split == "test":
        print("NOTE: test set is for ONE final run. Don't tune on it.\n")

    X, y = build_training_set("train", args.features, args.n_per_tile)
    print(f"Training rows: {X.shape[0]}, features: {X.shape[1]}, plant fraction: {y.mean():.3f}")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight=None if args.no_balance else "balanced",
        ),
    )
    model.fit(X, y)

    print(f"\nEvaluating on every pixel of the '{args.split}' tiles ({args.features} features)...")
    report(*evaluate(model, args.split, args.features))
    save_picture(model, args.split, args.features, f"pred_{args.features}_{args.split}.png")


if __name__ == "__main__":
    main()