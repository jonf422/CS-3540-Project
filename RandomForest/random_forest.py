import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, jaccard_score, f1_score,
                             accuracy_score, balanced_accuracy_score, matthews_corrcoef,
                             cohen_kappa_score, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, ConfusionMatrixDisplay)

from rf_data import build_table, CLASS_NAMES, ROOT
from rf_features import extract_features

NUM_TREES = 100

# loads one table from the cache
def load_split(split):

    X, y, image_id, row, col, names = build_table(split, extract_features)

    return X, y, image_id, row, col, [str(n) for n in names]


# pulled from CNN's report functions
# prints the metrics and saves the confusion matrix and ROC / precision-recall graphs
# prob is the predicted probability of crop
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
        "ROC AUC": roc_auc_score(y_true, prob),
        "average precision (PR AUC)": average_precision_score(y_true, prob),
    }
    width = max(len(k) for k in metrics)

    for k, v in metrics.items():

        print(f"{k:<{width}}  {v:.4f}")

    # confusion matrix graph with counts and row normalized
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

    # roc and precision-recall graphs (crop is the positive class)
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


# trains the decision tree
def train_tree(Xtr, ytr, Xva, yva, depth, min_samples_leaf, seed):

    # create and train tree
    tree = DecisionTreeClassifier(max_depth = depth, min_samples_leaf = min_samples_leaf, random_state = seed)
    tree.fit(Xtr, ytr)

    # evaluate tree
    f1 = f1_score(yva, tree.predict(Xva), average = "macro")
    print(f"Single Tree: Max Depth = {depth}, F1 = {f1:.4f}")

    return tree


# trains the random forest
def train_forest(Xtr, ytr, Xva, yva, max_depth, min_samples_leaf, seed):

    # train the random forest
    rf = RandomForestClassifier(n_estimators = NUM_TREES, max_depth = max_depth, min_samples_leaf = min_samples_leaf, n_jobs = -1, random_state = seed) # maybe add minsamples_leaf = 1
    rf.fit(Xtr, ytr)

    # evaluate the forest
    f1 = f1_score(yva, rf.predict(Xva), average = "macro")
    print(f"Radom Forest: # Trees = {NUM_TREES}, Max Depth = {max_depth}, F1 = {f1:.4f}")

    return rf


# shows how much val macro F1 drops when each feature is shuffled (bigger drop = more important)
def print_importance(model, X, y, names, seed):

    result = permutation_importance(model, X, y, scoring = "f1_macro", n_repeats = 5, n_jobs = -1, random_state = seed)
    print("Feature Importance:")

    for i in result.importances_mean.argsort()[::-1]:

        print(f"  {names[i]:20s} {result.importances_mean[i]:.4f}")


if __name__ == "__main__":

    seed = 42

    Xtr, ytr, *_ = load_split("train")
    Xva, yva, _, _, _, names = load_split("val")
    print("Data Split:")
    print(f"train {Xtr.shape}, val {Xva.shape}, {len(names)} features")

    # train decision tree
    print()
    tree = train_tree(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, depth=10, min_samples_leaf=5, seed=seed)

    # train random forest
    print()
    rf = train_forest(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, max_depth=20, min_samples_leaf=5, seed=seed)

    # calculate the importance of decision features
    print()
    print_importance(rf, Xva, yva, names, seed)

    # evaluate
    X, y, image_id, row, col, _ = load_split("test")

    print()
    print(f"Decision Tree Test Set Report:")
    tree_prob = tree.predict_proba(X)[:, 1]
    report(y, (tree_prob > 0.5).astype(int), tree_prob, os.path.join(ROOT, "RandomForest", "decision_tree_test"), "decision tree (test)")

    print()
    print(f"Random Forect Test Set Report:")
    prob = rf.predict_proba(X)[:, 1]
    pred = (prob > 0.5).astype(int)
    report(y, pred, prob, os.path.join(ROOT, "RandomForest", "random_forest_test"), "random forest (test)")

    # save predictions
    out = os.path.join(ROOT, "RandomForest",  f"random_forest_test.npz")
    np.savez(out, image_id = image_id, row = row, col = col, pred = pred + 1, prob = prob)
    print()
    print(f"Saved predictions: {out}")

