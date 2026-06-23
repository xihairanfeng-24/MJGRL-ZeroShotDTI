import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def predicted_labels_at_positive_rate(predictions, positive_rate):
    if not 0.0 < positive_rate < 1.0:
        raise ValueError("positive_rate must be in (0, 1)")

    num_predictions = len(predictions)
    num_positive = int(round(num_predictions * positive_rate))
    ranked_indices = np.argsort(-predictions, kind="stable")
    predicted_labels = np.zeros(num_predictions, dtype=int)
    predicted_labels[ranked_indices[:num_positive]] = 1
    return predicted_labels


def get_metrics(positive_probs, edge_label, threshold=0.5, positive_rate=None):
    predictions = positive_probs.detach().cpu().numpy()
    labels = edge_label.detach().cpu().numpy()
    if positive_rate is None:
        predicted_labels = (predictions >= threshold).astype(int)
    else:
        predicted_labels = predicted_labels_at_positive_rate(predictions, positive_rate)

    return {
        "auc": roc_auc_score(labels, predictions),
        "aupr": average_precision_score(labels, predictions),
        "acc": accuracy_score(labels, predicted_labels),
        "precision": precision_score(labels, predicted_labels, zero_division=0),
        "recall": recall_score(labels, predicted_labels, zero_division=0),
        "f1": f1_score(labels, predicted_labels, zero_division=0),
    }


def threshold_score(acc, precision, recall, f1, threshold_metric="balanced"):
    if threshold_metric == "balanced":
        return min(acc, precision, recall, f1)
    if threshold_metric == "mean_classification":
        return np.mean([acc, precision, recall, f1])
    metric_values = {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    if threshold_metric in metric_values:
        return metric_values[threshold_metric]
    valid_names = ["balanced", "mean_classification", *metric_values.keys()]
    raise ValueError(f"Unknown threshold metric: {threshold_metric}. Expected one of: {valid_names}")


def select_best_threshold(positive_probs, edge_label, threshold_metric="balanced"):
    predictions = positive_probs.detach().cpu().numpy()
    labels = edge_label.detach().cpu().numpy()
    best_threshold = 0.5
    best_score = -1.0

    for threshold in np.linspace(0.05, 0.95, 91):
        predicted_labels = (predictions >= threshold).astype(int)
        acc = accuracy_score(labels, predicted_labels)
        precision = precision_score(labels, predicted_labels, zero_division=0)
        recall = recall_score(labels, predicted_labels, zero_division=0)
        f1 = f1_score(labels, predicted_labels, zero_division=0)
        score = threshold_score(acc, precision, recall, f1, threshold_metric=threshold_metric)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold


def selection_score(metrics, selection_metric="balanced"):
    if selection_metric == "balanced":
        return min(metrics["acc"], metrics["precision"], metrics["recall"], metrics["f1"])
    if selection_metric == "mean_classification":
        return np.mean([metrics["acc"], metrics["precision"], metrics["recall"], metrics["f1"]])
    if selection_metric in metrics:
        return metrics[selection_metric]
    valid_names = ["balanced", "mean_classification", *metrics.keys()]
    raise ValueError(f"Unknown selection metric: {selection_metric}. Expected one of: {valid_names}")


def macro_relation_metric(positive_probs, edge_label, edge_type, metric_name):
    if metric_name not in {"auc", "aupr"}:
        raise ValueError("Macro relation selection supports only auc or aupr")
    values = []
    for relation_id in edge_type.unique():
        mask = edge_type == relation_id
        labels = edge_label[mask]
        if labels.unique().numel() < 2:
            continue
        values.append(get_metrics(positive_probs[mask], labels)[metric_name])
    if not values:
        raise ValueError("Macro relation selection needs at least one validation relation with both classes")
    return float(np.mean(values))
