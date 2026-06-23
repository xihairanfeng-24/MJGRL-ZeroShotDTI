import argparse
import os
from datetime import datetime

import numpy as np
import torch

from data_loader import split_train_val_test
from metrics import get_metrics, select_best_threshold
from models import RGCN_LP
from trainer import train
from utils import append_final_results, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Zero-shot Link Prediction in Bioinformatics Networks")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["MDNT", "MDNO"],
        help="Dataset names to run. MDNT maps to Luo; MDNO maps to Liu.",
    )
    parser.add_argument("--data_root", type=str, default="./data", help="Root directory of dataset folders")
    parser.add_argument(
        "--data_file",
        type=str,
        default="dataset.csv",
        help="Dataset CSV filename under each dataset's balanced_output folder; defaults to the original processed dataset.",
    )
    parser.add_argument(
        "--support_data_file",
        type=str,
        default=None,
        help="Optional dataset-relative positive auxiliary-edge CSV used for the RGCN graph and transductive feature propagation.",
    )
    parser.add_argument(
        "--support_max_edges",
        type=int,
        default=0,
        help="Optional cap for external support graph positive edges. 0 keeps all edges.",
    )
    parser.add_argument(
        "--support_sampling_seed",
        type=int,
        default=None,
        help="Optional fixed seed for external support-edge sampling across repeated data splits.",
    )
    parser.add_argument(
        "--support_sampling_mode",
        type=str,
        default="balanced",
        choices=["balanced", "bridge", "bridge_focus"],
        help="Sampling strategy for capped external support edges; bridge_focus concentrates on high-connectivity disease bridges.",
    )
    parser.add_argument(
        "--support_bridge_disease_limit",
        type=int,
        default=200,
        help="Maximum shared diseases retained first by bridge_focus sampling; must be positive.",
    )
    parser.add_argument(
        "--support_include_link_types",
        type=str,
        nargs="*",
        default=None,
        help="Optional allowlist of non-target relation names used from the external auxiliary graph.",
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        default="zero_shot",
        choices=["zero_shot", "random"],
        help="Data split mode. zero_shot holds out the target DTI relation; random reproduces legacy all-relation random splits.",
    )
    parser.add_argument(
        "--selection_link_types",
        type=str,
        nargs="*",
        default=None,
        help="Optional non-target validation relations used for checkpoint and threshold selection without changing training or test data.",
    )
    parser.add_argument(
        "--canonicalize_node_ids",
        action="store_true",
        help="Collapse node IDs that share the same node type and semantic identifier before splitting.",
    )
    parser.add_argument(
        "--clean_auxiliary_labels",
        action="store_true",
        help=(
            "Remove non-target negative labels that collide with full-graph positives and deduplicate auxiliary "
            "semantic pairs. The held-out DTI test relation is preserved unchanged."
        ),
    )
    parser.add_argument(
        "--grouped_pair_split",
        action="store_true",
        help="Split train/validation by unique semantic pairs so duplicate biological edges cannot cross the split.",
    )
    parser.add_argument(
        "--node_embedding_file",
        type=str,
        default=None,
        help="Optional dataset-relative CSV of precomputed node embeddings used to initialize RGCN nodes.",
    )
    parser.add_argument("--model_dir", type=str, default="./models", help="Directory for saved model checkpoints")
    parser.add_argument("--output_path", type=str, default="./output/final_results.txt", help="Result log path")
    parser.add_argument("--bert_path", type=str, default="./bert-base-uncased", help="Local BERT checkpoint path")
    parser.add_argument("--batch_size", type=int, default=65536, help="Batch size for label edges")
    parser.add_argument(
        "--support_graph_mode",
        type=str,
        default="train",
        choices=["train", "train_val", "global", "full", "context", "full_context", "label"],
        help=(
            "RGCN support graph source. train uses known training graph; train_val/global uses known positive train+val edges; "
            "full uses all positive edges for message passing; context/full_context use --support_data_file; "
            "label matches the original split-local graph behavior."
        ),
    )
    parser.add_argument(
        "--support_edge_filter",
        type=str,
        default="positive",
        choices=["all", "positive"],
        help="Edges used for RGCN message passing. positive keeps the data split unchanged but removes negative samples from the support graph.",
    )
    parser.add_argument(
        "--bidirectional_support",
        action="store_true",
        help="Add reverse edges to the RGCN support graph for message passing without changing labels or splits.",
    )
    parser.add_argument(
        "--node_feature_init",
        action="store_true",
        help="Initialize RGCN nodes from existing 64-dim biological/text features instead of one-hot node identities.",
    )
    parser.add_argument(
        "--transductive_feature_init",
        action="store_true",
        help=(
            "For strict zero-shot runs, use auxiliary-graph propagated 64-dim features for node initialization. "
            "Held-out DTI relation edges are excluded from propagation."
        ),
    )
    parser.add_argument(
        "--transductive_feature_fusion",
        type=str,
        default="replace",
        choices=["replace", "concat"],
        help="Use propagated features alone, or concatenate them with original node identity initialization.",
    )
    parser.add_argument(
        "--transductive_feature_graph_mode",
        type=str,
        default="context",
        choices=["context", "full_context", "strict_full_context"],
        help=(
            "Graph used only for transductive feature propagation. full_context uses every permitted external "
            "edge before sampling; strict_full_context uses every external non-target positive edge after "
            "zero-shot filtering. Both leave the RGCN support graph unchanged."
        ),
    )
    parser.add_argument(
        "--feature_propagation_steps",
        type=int,
        default=2,
        help="Number of auxiliary-graph propagation steps used with --transductive_feature_init.",
    )
    parser.add_argument(
        "--feature_propagation_alpha",
        type=float,
        default=0.5,
        help="Neighbor feature mixing weight used with --transductive_feature_init.",
    )
    parser.add_argument(
        "--feature_propagation_known_source_only",
        action="store_true",
        help=(
            "For propagated node initialization, aggregate messages only from graph nodes that have original "
            "64-dimensional features, so external featureless nodes do not contribute zero vectors."
        ),
    )
    parser.add_argument(
        "--transductive_query_edges",
        action="store_true",
        help=(
            "Allow all held-out DTI candidate pairs to participate in feature propagation without reading exist_label. "
            "This is a transductive-query protocol and must be reported explicitly."
        ),
    )
    parser.add_argument(
        "--transductive_query_support",
        action="store_true",
        help=(
            "Add deduplicated held-out DTI candidate pairs to the RGCN support graph without reading exist_label. "
            "This is an explicit transductive-query protocol."
        ),
    )
    parser.add_argument(
        "--bridge_features",
        action="store_true",
        help="Enable deterministic MDNT drug-disease-protein pair features computed from non-target support edges.",
    )
    parser.add_argument(
        "--bridge_hidden_dim",
        type=int,
        default=0,
        help="Optional trainable hidden dimension for bridge features. 0 disables the trainable bridge branch.",
    )
    parser.add_argument(
        "--bridge_prior_weight",
        type=float,
        default=0.0,
        help="Fixed positive-logit weight for one bridge feature; useful in strict DTI zero-shot where target labels are unseen.",
    )
    parser.add_argument(
        "--bridge_prior_index",
        type=int,
        default=7,
        help="Bridge feature index used by --bridge_prior_weight. Default 7 is expanded disease Jaccard.",
    )
    parser.add_argument(
        "--bridge_prior_weights",
        type=str,
        default=None,
        help=(
            "Optional comma-separated weights for all bridge features. "
            "When set, this overrides --bridge_prior_index/--bridge_prior_weight."
        ),
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate for optimizer")
    parser.add_argument("--optimizer_eps", type=float, default=1e-8, help="AdamW epsilon")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="none",
        choices=["none", "onecycle"],
        help="Learning-rate scheduler. The paper describes OneCycleLR.",
    )
    parser.add_argument(
        "--onecycle_max_lr",
        type=float,
        default=3e-4,
        help="Maximum learning rate used by OneCycleLR.",
    )
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience on validation loss")
    parser.add_argument(
        "--selection_metric",
        type=str,
        default="balanced",
        choices=["val_loss", "balanced", "mean_classification", "auc", "aupr", "acc", "precision", "recall", "f1"],
        help="Validation criterion used to save the best checkpoint",
    )
    parser.add_argument(
        "--relation_macro_selection",
        action="store_true",
        help="For AUC/AUPR checkpoint selection, average the metric within each validation relation rather than pooling heterogeneous edges.",
    )
    parser.add_argument("--repeat_time", type=int, default=1, help="Number of repeated runs per dataset")
    parser.add_argument(
        "--ensemble_predictions",
        action="store_true",
        help=(
            "For repeated strict zero-shot runs, additionally evaluate the mean test probability across runs; "
            "the ensemble threshold is selected from pooled validation predictions only."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Adam weight decay")
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.02,
        help="Label smoothing for CrossEntropyLoss. Use 0.0 for the paper-described plain cross entropy.",
    )
    parser.add_argument("--max_grad_norm", type=float, default=5.0, help="Gradient clipping norm; use 0 to disable")
    parser.add_argument(
        "--rgcn_dropout",
        type=float,
        default=0.3,
        help="Dropout applied to RGCN node initialization before message passing.",
    )
    parser.add_argument(
        "--prediction_blend",
        type=float,
        default=0.0,
        help="Weight of the specific MoE logits in the main prediction output; must be in [0, 1].",
    )
    parser.add_argument(
        "--graph_embedding_scale",
        type=float,
        default=1.0,
        help="Relative scale of RGCN-derived pair features before fusion with original edge features; must be non-negative.",
    )
    parser.add_argument(
        "--prediction_head",
        type=str,
        default="main",
        choices=["main", "specific", "fused", "shared"],
        help="Prediction head used for final metrics; main preserves the original evaluation intent",
    )
    parser.add_argument(
        "--score_fusion",
        type=str,
        default="none",
        choices=["none", "validation_logistic", "standardized_fixed"],
        help=(
            "Optional score fusion. validation_logistic fits a logistic calibrator on validation scores; "
            "standardized_fixed uses validation-score standardization and a fixed auxiliary-head weight."
        ),
    )
    parser.add_argument(
        "--fusion_heads",
        type=str,
        nargs="+",
        default=["main", "shared", "specific"],
        choices=["main", "shared", "specific"],
        help="Score heads used by --score_fusion validation_logistic.",
    )
    parser.add_argument(
        "--fusion_logistic_c",
        type=float,
        default=1.0,
        help="Inverse regularization strength for --score_fusion validation_logistic. Smaller values regularize more.",
    )
    parser.add_argument(
        "--fusion_aux_weight",
        type=float,
        default=0.05,
        help="Fixed weight for non-main heads under --score_fusion standardized_fixed.",
    )
    parser.add_argument(
        "--threshold_metric",
        type=str,
        default="balanced",
        choices=["balanced", "mean_classification", "acc", "precision", "recall", "f1"],
        help="Validation metric used to select the classification threshold",
    )
    parser.add_argument(
        "--threshold_strategy",
        type=str,
        default="validation",
        choices=["validation", "known_prevalence"],
        help=(
            "Classification strategy for final test metrics. validation applies the auxiliary-validation threshold; "
            "known_prevalence ranks test scores and predicts the configured positive fraction without reading test labels."
        ),
    )
    parser.add_argument(
        "--target_positive_rate",
        type=float,
        default=0.5,
        help="Known target positive fraction used only by --threshold_strategy known_prevalence.",
    )
    parser.add_argument(
        "--moe_routing",
        type=str,
        default="auto",
        choices=["auto", "soft", "uniform", "dynamic"],
        help="MoE routing mode. dynamic is temperature-scaled soft gating with a uniform prior for zero-shot stability.",
    )
    parser.add_argument("--routing_temperature", type=float, default=1.0, help="Soft/dynamic gate temperature; must be positive.")
    parser.add_argument(
        "--routing_uniform_prior",
        type=float,
        default=0.0,
        help="Uniform-prior weight used by dynamic routing; must be in [0, 1].",
    )
    parser.add_argument("--threshold_offset", type=float, default=0.0, help="Offset added to validation threshold")
    parser.add_argument("--orthogonality_loss_weight", type=float, default=0.1, help="Cosine orthogonality loss weight")
    parser.add_argument("--gate_balance_weight", type=float, default=0.01, help="Soft-gate load balancing weight")
    parser.add_argument("--expert_diversity_weight", type=float, default=0.0, help="Pairwise expert diversity weight")
    parser.add_argument("--shared_loss_weight", type=float, default=0.2, help="Shared predictor loss weight")
    parser.add_argument("--type_loss_weight", type=float, default=0.2, help="Relation-type classifier loss weight")
    parser.add_argument("--specific_loss_weight", type=float, default=0.5, help="MoE specific predictor loss weight")
    parser.add_argument("--expert_loss_weight", type=float, default=0.5, help="Per-expert predictor loss weight")
    return parser.parse_args()


DATASET_DIRS = {
    "MDNT": "Luo",
    "MNDT": "Luo",
    "MDNO": "Liu",
}


def normalize_dataset_name(dataset_name):
    normalized = dataset_name.upper()
    if normalized == "MNDT":
        return "MDNT"
    return normalized


def parse_bridge_prior_weights(value):
    if value is None:
        return None
    try:
        return [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise ValueError("--bridge_prior_weights must be a comma-separated list of numbers") from exc


def dataset_path(data_root, dataset_name, data_file):
    dataset_dir = DATASET_DIRS[dataset_name]
    return os.path.join(data_root, dataset_dir, "balanced_output", data_file)


def support_dataset_path(data_root, dataset_name, support_data_file):
    if not support_data_file:
        return None
    dataset_dir = DATASET_DIRS[dataset_name]
    return os.path.join(data_root, dataset_dir, support_data_file)


def node_embedding_path(data_root, dataset_name, node_embedding_file):
    if not node_embedding_file:
        return None
    dataset_dir = DATASET_DIRS[dataset_name]
    return os.path.join(data_root, dataset_dir, node_embedding_file)


def summarize_results(run_metrics):
    metric_names = ["auc", "aupr", "acc", "precision", "recall", "f1"]
    return {name: (np.mean([metrics[name] for metrics in run_metrics]), np.std([metrics[name] for metrics in run_metrics])) for name in metric_names}


def print_summary(metrics):
    print(f"Final Test AUC: {metrics['auc'][0]:.4f} ± {metrics['auc'][1]:.4f}")
    print(f"Final Test AUPR: {metrics['aupr'][0]:.4f} ± {metrics['aupr'][1]:.4f}")
    print(f"Final Test ACC: {metrics['acc'][0]:.4f} ± {metrics['acc'][1]:.4f}")
    print(f"Final Test Precision: {metrics['precision'][0]:.4f} ± {metrics['precision'][1]:.4f}")
    print(f"Final Test Recall: {metrics['recall'][0]:.4f} ± {metrics['recall'][1]:.4f}")
    print(f"Final Test F1: {metrics['f1'][0]:.4f} ± {metrics['f1'][1]:.4f}")


def summarize_ensemble_predictions(run_metrics, threshold_metric):
    test_labels = run_metrics[0]["_test_labels"]
    test_edge_index = run_metrics[0]["_test_edge_index"]
    if any(
        not torch.equal(test_labels, metrics["_test_labels"])
        or not torch.equal(test_edge_index, metrics["_test_edge_index"])
        for metrics in run_metrics[1:]
    ):
        raise RuntimeError("Cannot ensemble predictions because repeated runs do not share the same zero-shot test edges")

    pooled_val_probs = torch.cat([metrics["_val_probs"] for metrics in run_metrics])
    pooled_val_labels = torch.cat([metrics["_val_labels"] for metrics in run_metrics])
    threshold = select_best_threshold(pooled_val_probs, pooled_val_labels, threshold_metric=threshold_metric)
    ensemble_probs = torch.stack([metrics["_test_probs"] for metrics in run_metrics]).mean(dim=0)
    metrics = get_metrics(ensemble_probs, test_labels, threshold=threshold)
    metrics["threshold"] = threshold
    return metrics


def run_dataset(dataset_name, args):
    dataset_name = normalize_dataset_name(dataset_name)
    if dataset_name not in DATASET_DIRS:
        valid_names = ", ".join(sorted(name for name in DATASET_DIRS if name != "MNDT"))
        raise ValueError(f"Invalid dataset name: {dataset_name}. Expected one of: {valid_names}")

    run_metrics = []
    start_time = datetime.now()
    data_path = dataset_path(args.data_root, dataset_name, args.data_file)
    support_data_path = support_dataset_path(args.data_root, dataset_name, args.support_data_file)
    embedding_path = node_embedding_path(args.data_root, dataset_name, args.node_embedding_file)
    print(f"Loading {dataset_name} dataset from {data_path}!!!!")
    if support_data_path:
        print(f"Loading {dataset_name} support graph from {support_data_path}!!!!")
    if embedding_path:
        print(f"Loading {dataset_name} node embeddings from {embedding_path}!!!!")
    bridge_prior_weights = parse_bridge_prior_weights(args.bridge_prior_weights)

    for iteration in range(args.repeat_time):
        run_seed = args.seed + iteration
        print(f"Iteration {iteration + 1}/{args.repeat_time}")
        bundle = split_train_val_test(
            data_path,
            dataset_name,
            random_state=run_seed,
            split_mode=args.split_mode,
            canonicalize_node_ids=args.canonicalize_node_ids,
            node_embedding_path=embedding_path,
            support_dataset_path=support_data_path,
            support_max_edges=args.support_max_edges,
            support_sampling_seed=args.support_sampling_seed,
            support_sampling_mode=args.support_sampling_mode,
            support_bridge_disease_limit=args.support_bridge_disease_limit,
            support_include_link_types=args.support_include_link_types,
            selection_link_types=args.selection_link_types,
            node_feature_init=args.node_feature_init,
            transductive_feature_init=args.transductive_feature_init,
            transductive_feature_fusion=args.transductive_feature_fusion,
            transductive_feature_graph_mode=args.transductive_feature_graph_mode,
            feature_propagation_known_source_only=args.feature_propagation_known_source_only,
            feature_propagation_steps=args.feature_propagation_steps,
            feature_propagation_alpha=args.feature_propagation_alpha,
            transductive_query_edges=args.transductive_query_edges,
            transductive_query_support=args.transductive_query_support,
            bridge_features=args.bridge_features,
            clean_auxiliary_labels_enabled=args.clean_auxiliary_labels,
            grouped_pair_split=args.grouped_pair_split,
        )
        print(f"All train data is: {bundle.train_data}")
        print(f"The number of train samples is {bundle.train_data.edge_label.numel()}.")
        print(f"The number of val samples is {bundle.val_data.edge_label.numel()}.")
        if args.selection_link_types:
            print(f"The number of selection validation samples is {bundle.selection_val_data.edge_label.numel()}.")
        print(f"The number of test samples is {bundle.test_data.edge_label.numel()}.")

        setup_seed(run_seed)
        num_experts = int(bundle.train_data.edge_type.max().item()) + 1
        print(f"The number of experts is: {num_experts}")
        moe_routing = "uniform" if args.moe_routing == "auto" and dataset_name == "MDNT" else args.moe_routing
        if moe_routing == "auto":
            moe_routing = "soft"
        print(f"MoE routing mode: {moe_routing}")

        model = RGCN_LP(
            in_channels=128,
            hidden_channels=128,
            out_channels=64,
            num_relations=bundle.num_relations,
            num_experts=num_experts,
            init_sizes=bundle.init_sizes,
            bert_path=args.bert_path,
            moe_routing=moe_routing,
            rgcn_dropout=args.rgcn_dropout,
            prediction_blend=args.prediction_blend,
            routing_temperature=args.routing_temperature,
            routing_uniform_prior=args.routing_uniform_prior,
            graph_embedding_scale=args.graph_embedding_scale,
            bridge_feature_dim=bundle.bridge_feature_dim,
            bridge_hidden_dim=args.bridge_hidden_dim,
            bridge_prior_weight=args.bridge_prior_weight,
            bridge_prior_index=args.bridge_prior_index,
            bridge_prior_weights=bridge_prior_weights,
        )

        os.makedirs(args.model_dir, exist_ok=True)
        save_model_path = os.path.join(args.model_dir, f"{dataset_name}_rgcn_moe.pkl")
        metrics = train(
            model,
            bundle.train_data,
            bundle.val_data,
            bundle.selection_val_data,
            bundle.test_data,
            save_model_path,
            bundle.init_x,
            args,
            train_val_support_data=bundle.train_val_support_data,
            full_support_data=bundle.full_support_data,
            context_support_data=bundle.context_support_data,
            full_context_support_data=bundle.full_context_support_data,
            return_predictions=args.ensemble_predictions,
        )
        print(
            f"Final Test AUC: {metrics['auc']:.4f}, Test AUPR: {metrics['aupr']:.4f}, "
            f"Test ACC: {metrics['acc']:.4f}, Test Precision: {metrics['precision']:.4f}, "
            f"Test Recall: {metrics['recall']:.4f}, Test F1: {metrics['f1']:.4f}"
        )
        run_metrics.append(metrics)

    metrics = summarize_results(run_metrics)
    end_time = datetime.now()
    print_summary(metrics)
    append_final_results(args.output_path, dataset_name, start_time, end_time, metrics)
    if args.ensemble_predictions:
        ensemble_metrics = summarize_ensemble_predictions(run_metrics, args.threshold_metric)
        print(
            f"Ensemble Test Threshold: {ensemble_metrics['threshold']:.2f} | "
            f"AUC: {ensemble_metrics['auc']:.4f}, AUPR: {ensemble_metrics['aupr']:.4f}, "
            f"ACC: {ensemble_metrics['acc']:.4f}, Precision: {ensemble_metrics['precision']:.4f}, "
            f"Recall: {ensemble_metrics['recall']:.4f}, F1: {ensemble_metrics['f1']:.4f}"
        )
        ensemble_summary = {name: (ensemble_metrics[name], 0.0) for name in ["auc", "aupr", "acc", "precision", "recall", "f1"]}
        append_final_results(args.output_path, f"{dataset_name}_ENSEMBLE", start_time, end_time, ensemble_summary)


def main(args):
    if not 0.0 <= args.rgcn_dropout < 1.0:
        raise ValueError("--rgcn_dropout must be in [0, 1)")
    if not 0.0 <= args.prediction_blend <= 1.0:
        raise ValueError("--prediction_blend must be in [0, 1]")
    if args.routing_temperature <= 0.0:
        raise ValueError("--routing_temperature must be positive")
    if args.optimizer_eps <= 0.0:
        raise ValueError("--optimizer_eps must be positive")
    if args.onecycle_max_lr <= 0.0:
        raise ValueError("--onecycle_max_lr must be positive")
    if not 0.0 <= args.label_smoothing < 1.0:
        raise ValueError("--label_smoothing must be in [0, 1)")
    if not 0.0 <= args.routing_uniform_prior <= 1.0:
        raise ValueError("--routing_uniform_prior must be in [0, 1]")
    if not 0.0 < args.target_positive_rate < 1.0:
        raise ValueError("--target_positive_rate must be in (0, 1)")
    if args.graph_embedding_scale < 0.0:
        raise ValueError("--graph_embedding_scale must be non-negative")
    if args.bridge_hidden_dim < 0:
        raise ValueError("--bridge_hidden_dim must be non-negative")
    if args.bridge_prior_index < 0:
        raise ValueError("--bridge_prior_index must be non-negative")
    if (args.bridge_hidden_dim > 0 or args.bridge_prior_weight != 0.0 or args.bridge_prior_weights is not None) and not args.bridge_features:
        raise ValueError("--bridge_hidden_dim/--bridge_prior_weight/--bridge_prior_weights require --bridge_features")
    if args.support_bridge_disease_limit < 1:
        raise ValueError("--support_bridge_disease_limit must be positive")
    if args.relation_macro_selection and args.selection_metric not in {"auc", "aupr"}:
        raise ValueError("--relation_macro_selection requires --selection_metric auc or aupr")
    if args.ensemble_predictions and (args.split_mode != "zero_shot" or args.repeat_time < 2):
        raise ValueError("--ensemble_predictions requires --split_mode zero_shot and --repeat_time >= 2")
    if args.score_fusion in {"validation_logistic", "standardized_fixed"}:
        if not args.fusion_heads:
            raise ValueError("--score_fusion requires at least one --fusion_heads value")
        if len(set(args.fusion_heads)) != len(args.fusion_heads):
            raise ValueError("--fusion_heads must not contain duplicates")
    if args.score_fusion == "validation_logistic":
        if args.fusion_logistic_c <= 0.0:
            raise ValueError("--fusion_logistic_c must be positive")
    for dataset_name in args.datasets:
        run_dataset(dataset_name, args)


if __name__ == "__main__":
    main(parse_args())
