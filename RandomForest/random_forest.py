import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, jaccard_score, f1_score

from rf_data import build_table, CLASS_NAMES, ROOT
from rf_features import extract_features

NUM_TREES = 100

# loads one table from the cache
def load_split(split):

    X, y, image_id, row, col, names = build_table(split, extract_features)

    return X, y, image_id, row, col, [str(n) for n in names]


# pulled from CNN's report functions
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
    report(y, tree.predict(X))

    print()
    print(f"Random Forect Test Set Report:")
    prob = rf.predict_proba(X)[:, 1]
    pred = (prob > 0.5).astype(int)
    report(y, pred)

    # save predictions
    out = os.path.join(ROOT, "RandomForest",  f"random_forest_test.npz")
    np.savez(out, image_id = image_id, row = row, col = col, pred = pred + 1, prob = prob)
    print()
    print(f"Saved predictions: {out}")

