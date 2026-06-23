import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.linear_model import LogisticRegression

from config import DEVICE
from metrics import get_metrics, macro_relation_metric, select_best_threshold, selection_score


def split_data_into_batches(data, batch_size, support_data=None):
    support_data = support_data or data
    num_edges = data.edge_index.size(1)
    batches = []

    for start_idx in range(0, num_edges, batch_size):
        end_idx = min(start_idx + batch_size, num_edges)
        batch = Data(
            edge_index=support_data.edge_index,
            edge_type=support_data.edge_type,
            edge_label=data.edge_label[start_idx:end_idx],
            edge_label_index=data.edge_label_index[:, start_idx:end_idx],
            label_edge_type=data.edge_type[start_idx:end_idx],
            left_features=data.left_features[:, start_idx:end_idx],
            right_features=data.right_features[:, start_idx:end_idx],
        )
        if hasattr(data, "bridge_features"):
            batch.bridge_features = data.bridge_features[start_idx:end_idx]
        batches.append(batch)

    return batches


def filter_positive_support_edges(data):
    positive_mask = data.edge_label.long() == 1
    return Data(
        edge_index=data.edge_index[:, positive_mask],
        edge_type=data.edge_type[positive_mask],
        edge_label=data.edge_label[positive_mask],
        edge_label_index=data.edge_label_index[:, positive_mask],
        left_features=data.left_features[:, positive_mask],
        right_features=data.right_features[:, positive_mask],
    ).to(DEVICE)


def make_bidirectional_support(data):
    return Data(
        edge_index=torch.cat([data.edge_index, data.edge_index.flip(0)], dim=1),
        edge_type=torch.cat([data.edge_type, data.edge_type], dim=0),
    ).to(DEVICE)


def soft_target_cross_entropy(logits, target_probs):
    return -(target_probs * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def pairwise_expert_diversity_loss(expert_logits):
    losses = []
    for idx in range(0, len(expert_logits) - 1, 2):
        target_probs = F.softmax(expert_logits[idx + 1].detach(), dim=1)
        losses.append(soft_target_cross_entropy(expert_logits[idx], target_probs))
    return losses


def gate_balance_loss(gate_weights):
    mean_gate = gate_weights.mean(dim=0)
    uniform_gate = torch.full_like(mean_gate, 1.0 / mean_gate.numel())
    return F.mse_loss(mean_gate, uniform_gate)


def compute_loss(
    output,
    edge_labels,
    type_labels,
    criterion,
    gate_balance_weight=0.01,
    expert_diversity_weight=1.0,
    orthogonality_loss_weight=0.1,
    shared_loss_weight=0.2,
    type_loss_weight=0.2,
    specific_loss_weight=0.5,
    expert_loss_weight=0.5,
):
    main_link_prediction_loss = criterion(output.main_logits, edge_labels)
    common_prediction_loss = criterion(output.shared_logits, edge_labels)
    type_classification_loss = criterion(output.type_logits, type_labels)
    expert_losses = torch.stack([criterion(expert, edge_labels) for expert in output.expert_logits]).mean()
    pairwise_losses = pairwise_expert_diversity_loss(output.expert_logits)
    specific_prediction_loss = criterion(output.specific_logits, edge_labels)
    balance_loss = gate_balance_loss(output.gate_weights)

    pairwise_loss = sum(pairwise_losses) if pairwise_losses else torch.zeros((), device=edge_labels.device)
    return (
        main_link_prediction_loss
        + shared_loss_weight * common_prediction_loss
        + type_loss_weight * type_classification_loss
        + specific_loss_weight * specific_prediction_loss
        + expert_loss_weight * expert_losses
        - 0.1 * expert_diversity_weight * pairwise_loss
        + orthogonality_loss_weight * output.ortho_loss
        + gate_balance_weight * balance_loss
    )


def select_prediction_logits(output, prediction_head="main"):
    if prediction_head == "main":
        return output.prediction_logits
    if prediction_head == "specific":
        return output.specific_logits
    if prediction_head == "fused":
        return 0.5 * (output.main_logits + output.specific_logits)
    if prediction_head == "shared":
        return output.shared_logits
    raise ValueError(f"Unknown prediction head: {prediction_head}")


def build_prediction_data(data, support_data=None):
    support_data = support_data or data
    prediction_data = Data(
        edge_index=support_data.edge_index,
        edge_type=support_data.edge_type,
        edge_label=data.edge_label,
        edge_label_index=data.edge_label_index,
        label_edge_type=data.edge_type,
        left_features=data.left_features,
        right_features=data.right_features,
    ).to(DEVICE)
    if hasattr(data, "bridge_features"):
        prediction_data.bridge_features = data.bridge_features.to(DEVICE)
    return prediction_data


def predict_positive_probs(model, data, init_x, support_data=None, prediction_head="main"):
    prediction_data = build_prediction_data(data, support_data=support_data)
    output = model(prediction_data, prediction_data.edge_label_index, init_x)
    prediction_logits = select_prediction_logits(output, prediction_head=prediction_head)
    return prediction_logits.softmax(dim=1)[:, 1], output


def logits_to_margin(logits):
    return (logits[:, 1] - logits[:, 0]).detach().cpu().numpy()


def collect_fusion_features(model, data, init_x, support_data=None, fusion_heads=None):
    fusion_heads = fusion_heads or ["main", "shared", "specific"]
    prediction_data = build_prediction_data(data, support_data=support_data)
    output = model(prediction_data, prediction_data.edge_label_index, init_x)
    head_logits = {
        "main": output.prediction_logits,
        "shared": output.shared_logits,
        "specific": output.specific_logits,
    }
    unknown_heads = [head for head in fusion_heads if head not in head_logits]
    if unknown_heads:
        raise ValueError(f"Unknown fusion heads: {unknown_heads}")
    features = np.column_stack([logits_to_margin(head_logits[head]) for head in fusion_heads])
    return features


def fit_validation_logistic_fusion(model, val_data, init_x, support_data=None, fusion_heads=None, logistic_c=1.0):
    model.eval()
    with torch.no_grad():
        val_features = collect_fusion_features(
            model,
            val_data,
            init_x,
            support_data=support_data,
            fusion_heads=fusion_heads,
        )
    val_labels = val_data.edge_label.long().detach().cpu().numpy()
    calibrator = LogisticRegression(
        C=logistic_c,
        class_weight="balanced",
        max_iter=1000,
        random_state=0,
        solver="lbfgs",
    )
    calibrator.fit(val_features, val_labels)
    return calibrator


def predict_fused_positive_probs(model, data, init_x, calibrator, support_data=None, fusion_heads=None):
    model.eval()
    with torch.no_grad():
        features = collect_fusion_features(
            model,
            data,
            init_x,
            support_data=support_data,
            fusion_heads=fusion_heads,
        )
    positive_probs = calibrator.predict_proba(features)[:, 1]
    return torch.tensor(positive_probs, dtype=torch.float32, device=DEVICE)


def predict_standardized_fixed_fusion_probs(
    model,
    val_data,
    data,
    init_x,
    support_data=None,
    fusion_heads=None,
    aux_weight=0.05,
):
    fusion_heads = fusion_heads or ["main", "shared", "specific"]
    model.eval()
    with torch.no_grad():
        val_features = collect_fusion_features(
            model,
            val_data,
            init_x,
            support_data=support_data,
            fusion_heads=fusion_heads,
        )
        test_features = collect_fusion_features(
            model,
            data,
            init_x,
            support_data=support_data,
            fusion_heads=fusion_heads,
        )
    mean = val_features.mean(axis=0, keepdims=True)
    std = val_features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    z_features = (test_features - mean) / std
    weights = np.array([1.0 if head == "main" else aux_weight for head in fusion_heads], dtype=np.float32)
    scores = z_features @ weights
    positive_probs = 1.0 / (1.0 + np.exp(-scores))
    return torch.tensor(positive_probs, dtype=torch.float32, device=DEVICE)


def evaluate(
    model,
    data,
    init_x,
    threshold=0.5,
    positive_rate=None,
    prefix="Test",
    support_data=None,
    prediction_head="main",
):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    edge_labels = data.edge_label.long()

    with torch.no_grad():
        positive_probs, output = predict_positive_probs(
            model,
            data,
            init_x,
            support_data=support_data,
            prediction_head=prediction_head,
        )
        prediction_logits = select_prediction_logits(output, prediction_head=prediction_head)
        test_loss = criterion(prediction_logits, edge_labels)
        metrics = get_metrics(
            positive_probs,
            edge_labels,
            threshold=threshold,
            positive_rate=positive_rate,
        )

    classification_setting = (
        f"Known Positive Rate: {positive_rate:.2f}"
        if positive_rate is not None
        else f"Threshold: {threshold:.2f}"
    )
    print(
        f"{prefix} Loss: {test_loss.item()} | {classification_setting} | "
        f"AUC: {metrics['auc']:.4f}, AUPR: {metrics['aupr']:.4f}, ACC: {metrics['acc']:.4f}, "
        f"Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}"
    )
    metrics["threshold"] = threshold
    metrics["positive_rate"] = positive_rate
    return metrics


def evaluate_validation_logistic_fusion(
    model,
    val_data,
    test_data,
    init_x,
    threshold=0.5,
    positive_rate=None,
    support_data=None,
    fusion_heads=None,
    logistic_c=1.0,
):
    calibrator = fit_validation_logistic_fusion(
        model,
        val_data,
        init_x,
        support_data=support_data,
        fusion_heads=fusion_heads,
        logistic_c=logistic_c,
    )
    positive_probs = predict_fused_positive_probs(
        model,
        test_data,
        init_x,
        calibrator,
        support_data=support_data,
        fusion_heads=fusion_heads,
    )
    metrics = get_metrics(
        positive_probs,
        test_data.edge_label.long(),
        threshold=threshold,
        positive_rate=positive_rate,
    )
    metrics["threshold"] = threshold
    metrics["positive_rate"] = positive_rate
    metrics["fusion_heads"] = ",".join(fusion_heads or ["main", "shared", "specific"])
    return metrics


def evaluate_standardized_fixed_fusion(
    model,
    val_data,
    test_data,
    init_x,
    threshold=0.5,
    positive_rate=None,
    support_data=None,
    fusion_heads=None,
    aux_weight=0.05,
):
    positive_probs = predict_standardized_fixed_fusion_probs(
        model,
        val_data,
        test_data,
        init_x,
        support_data=support_data,
        fusion_heads=fusion_heads,
        aux_weight=aux_weight,
    )
    metrics = get_metrics(
        positive_probs,
        test_data.edge_label.long(),
        threshold=threshold,
        positive_rate=positive_rate,
    )
    metrics["threshold"] = threshold
    metrics["positive_rate"] = positive_rate
    metrics["fusion_heads"] = ",".join(fusion_heads or ["main", "shared", "specific"])
    metrics["fusion_aux_weight"] = aux_weight
    return metrics


def train(
    model,
    train_data,
    val_data,
    selection_val_data,
    test_data,
    save_model_path,
    init_x,
    args,
    train_val_support_data=None,
    full_support_data=None,
    context_support_data=None,
    full_context_support_data=None,
    return_predictions=False,
):
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        eps=args.optimizer_eps,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    best_selection_value = float("inf") if args.selection_metric == "val_loss" else -float("inf")
    best_model = None
    no_improve_epochs = 0

    if args.split_mode == "zero_shot" and args.support_graph_mode in {"full", "full_context"}:
        raise ValueError(
            "Strict zero-shot evaluation cannot use full/full_context support graphs because they may expose held-out DTI edges"
        )

    if args.support_graph_mode == "train":
        support_data = filter_positive_support_edges(train_data) if args.support_edge_filter == "positive" else train_data
    elif args.support_graph_mode in {"train_val", "global"}:
        support_data = train_val_support_data
    elif args.support_graph_mode == "full":
        support_data = full_support_data
    elif args.support_graph_mode == "context":
        if context_support_data is None:
            raise ValueError("--support_graph_mode context requires --support_data_file")
        support_data = context_support_data
    elif args.support_graph_mode == "full_context":
        if full_context_support_data is None:
            raise ValueError("--support_graph_mode full_context requires --support_data_file")
        support_data = full_context_support_data
    else:
        support_data = None
    if support_data is not None and args.bidirectional_support:
        support_data = make_bidirectional_support(support_data)
    support_edges = data_edges = train_data.edge_index.size(1)
    if support_data is not None:
        support_edges = support_data.edge_index.size(1)
    print(f"RGCN support graph mode: {args.support_graph_mode} | support edges: {support_edges} | train label edges: {data_edges}")
    train_batches = split_data_into_batches(train_data, args.batch_size, support_data=support_data)
    val_batches = split_data_into_batches(val_data, args.batch_size, support_data=support_data)
    scheduler = None
    if args.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.onecycle_max_lr,
            epochs=args.epochs,
            steps_per_epoch=len(train_batches),
        )
    if selection_val_data is None:
        selection_val_data = val_data

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for batch in train_batches:
            optimizer.zero_grad()
            batch = batch.to(DEVICE)

            edge_labels = batch.edge_label.long()
            type_labels = batch.label_edge_type.long()
            output = model(batch, batch.edge_label_index, init_x)
            final_loss = compute_loss(
                output,
                edge_labels,
                type_labels,
                criterion,
                gate_balance_weight=args.gate_balance_weight,
                expert_diversity_weight=args.expert_diversity_weight,
                orthogonality_loss_weight=args.orthogonality_loss_weight,
                shared_loss_weight=args.shared_loss_weight,
                type_loss_weight=args.type_loss_weight,
                specific_loss_weight=args.specific_loss_weight,
                expert_loss_weight=args.expert_loss_weight,
            )

            final_loss.backward()
            if args.max_grad_norm and args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_loss += final_loss.item()

        print(f"Epoch {epoch + 1}, Training Loss: {total_loss / len(train_batches)}, lr: {optimizer.param_groups[0]['lr']:.2e}")

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for batch in val_batches:
                batch = batch.to(DEVICE)
                edge_labels = batch.edge_label.long()
                type_labels = batch.label_edge_type.long()
                output = model(batch, batch.edge_label_index, init_x)
                val_loss += compute_loss(
                    output,
                    edge_labels,
                    type_labels,
                    criterion,
                    gate_balance_weight=args.gate_balance_weight,
                    expert_diversity_weight=args.expert_diversity_weight,
                    orthogonality_loss_weight=args.orthogonality_loss_weight,
                    shared_loss_weight=args.shared_loss_weight,
                    type_loss_weight=args.type_loss_weight,
                    specific_loss_weight=args.specific_loss_weight,
                    expert_loss_weight=args.expert_loss_weight,
                )

            val_loss /= len(val_batches)

            if args.selection_metric == "val_loss":
                selection_value = val_loss.item()
                improved = selection_value < best_selection_value
            else:
                val_probs, _ = predict_positive_probs(
                    model,
                    selection_val_data,
                    init_x,
                    support_data=support_data,
                    prediction_head=args.prediction_head,
                )
                val_labels = selection_val_data.edge_label.long()
                val_threshold = select_best_threshold(
                    val_probs,
                    val_labels,
                    threshold_metric=args.threshold_metric,
                )
                val_threshold = min(0.95, max(0.05, val_threshold + args.threshold_offset))
                val_metrics = get_metrics(val_probs, val_labels, threshold=val_threshold)
                if args.relation_macro_selection and args.selection_metric in {"auc", "aupr"}:
                    selection_value = macro_relation_metric(
                        val_probs,
                        val_labels,
                        selection_val_data.edge_type.long(),
                        args.selection_metric,
                    )
                else:
                    selection_value = selection_score(val_metrics, args.selection_metric)
                improved = selection_value > best_selection_value

            if improved:
                best_selection_value = selection_value
                best_model = copy.deepcopy(model.state_dict())
                torch.save(best_model, save_model_path)
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

        print(f"Epoch {epoch + 1}, Validation Loss: {val_loss.item()} | Selection: {best_selection_value:.6f}")
        if args.patience > 0 and no_improve_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}; best {args.selection_metric}: {best_selection_value:.6f}")
            break

    if best_model is not None:
        model.load_state_dict(best_model)

    with torch.no_grad():
        val_probs, _ = predict_positive_probs(
            model,
            selection_val_data,
            init_x,
            support_data=support_data,
            prediction_head=args.prediction_head,
        )
        val_labels = selection_val_data.edge_label.long()
        best_threshold = select_best_threshold(
            val_probs,
            val_labels,
            threshold_metric=args.threshold_metric,
        )
        best_threshold = min(0.95, max(0.05, best_threshold + args.threshold_offset))
    print(f"Best threshold selected on validation set: {best_threshold:.2f}")

    positive_rate = args.target_positive_rate if args.threshold_strategy == "known_prevalence" else None
    if args.score_fusion == "validation_logistic":
        metrics = evaluate_validation_logistic_fusion(
            model,
            selection_val_data,
            test_data,
            init_x,
            threshold=best_threshold,
            positive_rate=positive_rate,
            support_data=support_data,
            fusion_heads=args.fusion_heads,
            logistic_c=args.fusion_logistic_c,
        )
        print(f"Validation logistic fusion heads: {metrics['fusion_heads']}")
    elif args.score_fusion == "standardized_fixed":
        metrics = evaluate_standardized_fixed_fusion(
            model,
            selection_val_data,
            test_data,
            init_x,
            threshold=best_threshold,
            positive_rate=positive_rate,
            support_data=support_data,
            fusion_heads=args.fusion_heads,
            aux_weight=args.fusion_aux_weight,
        )
        print(
            f"Standardized fixed fusion heads: {metrics['fusion_heads']} | "
            f"aux weight: {metrics['fusion_aux_weight']:.4f}"
        )
    else:
        metrics = evaluate(
            model,
            test_data,
            init_x,
            threshold=best_threshold,
            positive_rate=positive_rate,
            support_data=support_data,
            prediction_head=args.prediction_head,
        )
    if return_predictions:
        with torch.no_grad():
            if args.score_fusion == "validation_logistic":
                calibrator = fit_validation_logistic_fusion(
                    model,
                    selection_val_data,
                    init_x,
                    support_data=support_data,
                    fusion_heads=args.fusion_heads,
                    logistic_c=args.fusion_logistic_c,
                )
                test_probs = predict_fused_positive_probs(
                    model,
                    test_data,
                    init_x,
                    calibrator,
                    support_data=support_data,
                    fusion_heads=args.fusion_heads,
                )
            elif args.score_fusion == "standardized_fixed":
                test_probs = predict_standardized_fixed_fusion_probs(
                    model,
                    selection_val_data,
                    test_data,
                    init_x,
                    support_data=support_data,
                    fusion_heads=args.fusion_heads,
                    aux_weight=args.fusion_aux_weight,
                )
            else:
                test_probs, _ = predict_positive_probs(
                    model,
                    test_data,
                    init_x,
                    support_data=support_data,
                    prediction_head=args.prediction_head,
                )
        metrics["_test_probs"] = test_probs.detach().cpu()
        metrics["_test_labels"] = test_data.edge_label.long().detach().cpu()
        metrics["_test_edge_index"] = test_data.edge_label_index.long().detach().cpu()
        metrics["_val_probs"] = val_probs.detach().cpu()
        metrics["_val_labels"] = val_labels.detach().cpu()
    return metrics
