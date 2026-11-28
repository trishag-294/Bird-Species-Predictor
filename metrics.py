"""Top-k accuracy, per-species accuracy, and most-confused species pairs."""
import numpy as np
from sklearn.metrics import confusion_matrix


def top_k_indices(probs, k):
    """Indices of the k highest scores per row, best first."""
    probs = np.asarray(probs)
    k = min(k, probs.shape[1])
    return np.argsort(-probs, axis=1)[:, :k]


def top_k_accuracy(probs, y_true, k):
    if len(y_true) == 0:
        return 0.0
    top = top_k_indices(probs, k)
    return float(np.mean([y in row for y, row in zip(y_true, top)]))


def per_class_accuracy(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    totals = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.where(totals > 0, cm.diagonal() / totals, np.nan)
    return acc


def most_confused_pairs(y_true, y_pred, class_names, n=10):
    """Return [(true_name, predicted_name, count), ...] for the biggest off-diagonal cells."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm, axis=None)[:n]
    pairs = []
    for idx in flat:
        i, j = np.unravel_index(idx, cm.shape)
        if cm[i, j] == 0:
            break
        pairs.append((class_names[i], class_names[j], int(cm[i, j])))
    return pairs


def build_report(probs, y_true, class_names):
    y_true = np.asarray(y_true)
    y_pred = np.argmax(probs, axis=1)
    per_cls = per_class_accuracy(y_true, y_pred, len(class_names))
    order = np.argsort(per_cls)
    return {
        "n_test_images": int(len(y_true)),
        "top1_accuracy": top_k_accuracy(probs, y_true, 1),
        "top5_accuracy": top_k_accuracy(probs, y_true, 5),
        "worst_10_species": [(class_names[i], round(float(per_cls[i]), 3)) for i in order[:10]],
        "best_10_species": [(class_names[i], round(float(per_cls[i]), 3)) for i in order[::-1][:10]],
        "most_confused_pairs": most_confused_pairs(y_true, y_pred, class_names),
        "per_species_accuracy": {
            class_names[i]: (None if np.isnan(a) else round(float(a), 3)) for i, a in enumerate(per_cls)
        },
    }
