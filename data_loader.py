from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from config import DEVICE


TEST_LINK_TYPES = {
    "MDNT": "drug_protein",
    "MNDT": "drug_protein",
    "MDNO": "drug_target",
}
SYMMETRIC_LINK_TYPES = {"drug_drug", "protein_protein"}


@dataclass
class DatasetBundle:
    train_data: Data
    val_data: Data
    selection_val_data: Data
    test_data: Data
    train_val_support_data: Data
    full_support_data: Data
    context_support_data: Data | None
    full_context_support_data: Data | None
    init_x: list
    init_sizes: list
    num_relations: int
    node_types: np.ndarray
    edge_types: np.ndarray
    bridge_feature_dim: int = 0


def create_data_object(
    edge_index,
    edge_type,
    edge_label,
    edge_label_index,
    left_features,
    right_features,
    bridge_features=None,
    device=DEVICE,
):
    data = Data(
        edge_index=edge_index.to(device),
        edge_type=edge_type.to(device),
        edge_label=edge_label.to(device),
        edge_label_index=edge_label_index.to(device),
        left_features=left_features.to(device),
        right_features=right_features.to(device),
    )
    if bridge_features is not None:
        data.bridge_features = bridge_features.to(device)
    return data


def parse_feature_string(feature_str):
    cleaned_str = feature_str.strip("[]").replace("\n", " ")
    return np.fromstring(cleaned_str, sep=" ", dtype=float)


def build_node_feature_table(data):
    left = data[["left_node_id", "left_node_type", "left_feature"]].rename(
        columns={"left_node_id": "node_id", "left_node_type": "node_type", "left_feature": "feature"}
    )
    right = data[["right_node_id", "right_node_type", "right_feature"]].rename(
        columns={"right_node_id": "node_id", "right_node_type": "node_type", "right_feature": "feature"}
    )
    node_rows = pd.concat([left, right], ignore_index=True).drop_duplicates("node_id")
    return {
        int(row.node_id): parse_feature_string(row.feature)
        for row in node_rows.itertuples(index=False)
    }


def canonicalize_node_ids_by_semantics(data):
    left = data[["left_node_id", "left_node_type", "left_node_dan"]].rename(
        columns={"left_node_id": "node_id", "left_node_type": "node_type", "left_node_dan": "node_dan"}
    )
    right = data[["right_node_id", "right_node_type", "right_node_dan"]].rename(
        columns={"right_node_id": "node_id", "right_node_type": "node_type", "right_node_dan": "node_dan"}
    )
    nodes = pd.concat([left, right], ignore_index=True).drop_duplicates()
    semantic_counts = nodes.groupby(["node_type", "node_dan"])["node_id"].nunique()
    aliases = semantic_counts[semantic_counts > 1]
    canonical_ids = nodes.groupby(["node_type", "node_dan"])["node_id"].min().to_dict()
    canonicalized = data.copy()
    canonicalized["left_node_id"] = [
        canonical_ids[(node_type, node_dan)]
        for node_type, node_dan in zip(canonicalized["left_node_type"], canonicalized["left_node_dan"])
    ]
    canonicalized["right_node_id"] = [
        canonical_ids[(node_type, node_dan)]
        for node_type, node_dan in zip(canonicalized["right_node_type"], canonicalized["right_node_dan"])
    ]
    print(
        "Semantic node ID canonicalization: "
        f"aliased semantic nodes={len(aliases)} | collapsed extra IDs={int((aliases - 1).sum())}"
    )
    return canonicalized


def semantic_pair_key(row):
    left = (str(row["left_node_type"]).lower(), str(row["left_node_dan"]))
    right = (str(row["right_node_type"]).lower(), str(row["right_node_dan"]))
    link_type = str(row["link_type"])
    if link_type in SYMMETRIC_LINK_TYPES:
        left, right = sorted((left, right))
    return (link_type, left, right)


def semantic_pair_key_series(data):
    link_type = data["link_type"].astype(str)
    left = data["left_node_type"].astype(str).str.lower() + "\x1f" + data["left_node_dan"].astype(str)
    right = data["right_node_type"].astype(str).str.lower() + "\x1f" + data["right_node_dan"].astype(str)
    swap = link_type.isin(SYMMETRIC_LINK_TYPES) & left.gt(right)
    canonical_left = left.where(~swap, right)
    canonical_right = right.where(~swap, left)
    return link_type + "\x1e" + canonical_left + "\x1e" + canonical_right


def add_semantic_pair_keys(data):
    keyed = data.copy()
    keyed["_semantic_pair_key"] = semantic_pair_key_series(keyed)
    return keyed


def clean_auxiliary_labels(data, support_data, target_link_type):
    keyed = add_semantic_pair_keys(data)
    support_positive = support_data[support_data["exist_label"] == 1]
    support_positive_keys = set(semantic_pair_key_series(support_positive))
    auxiliary_mask = keyed["link_type"] != target_link_type
    invalid_negative_mask = (
        auxiliary_mask
        & keyed["exist_label"].eq(0)
        & keyed["_semantic_pair_key"].isin(support_positive_keys)
    )
    invalid_negative_count = int(invalid_negative_mask.sum())
    cleaned = keyed[~invalid_negative_mask].copy()

    auxiliary = cleaned[cleaned["link_type"] != target_link_type]
    target = cleaned[cleaned["link_type"] == target_link_type]
    duplicate_count = int(auxiliary.duplicated("_semantic_pair_key", keep="first").sum())
    auxiliary = auxiliary.drop_duplicates("_semantic_pair_key", keep="first")
    cleaned = pd.concat([auxiliary, target], ignore_index=True).drop(columns="_semantic_pair_key")
    print(
        "Auxiliary label cleaning: "
        f"removed false negatives={invalid_negative_count} | removed duplicate pairs={duplicate_count} | "
        f"target rows preserved={len(target)}"
    )
    return cleaned


def grouped_pair_train_test_split(data, test_size, random_state):
    keyed = add_semantic_pair_keys(data)
    group_summary = keyed.groupby("_semantic_pair_key", sort=False).agg(
        link_type=("link_type", "first"),
        exist_label=("exist_label", "first"),
        label_count=("exist_label", "nunique"),
    )
    conflicts = group_summary[group_summary["label_count"] > 1]
    if len(conflicts):
        raise ValueError(
            f"Grouped pair split requires conflict-free labels; found {len(conflicts)} conflicting semantic pairs"
        )
    train_groups, test_groups = train_test_split(
        group_summary.index.to_numpy(),
        test_size=test_size,
        random_state=random_state,
        stratify=group_summary[["link_type", "exist_label"]],
    )
    train_data = keyed[keyed["_semantic_pair_key"].isin(set(train_groups))].drop(columns="_semantic_pair_key")
    test_data = keyed[keyed["_semantic_pair_key"].isin(set(test_groups))].drop(columns="_semantic_pair_key")
    print(
        "Grouped semantic-pair split: "
        f"train pairs={len(train_groups)} | held-out pairs={len(test_groups)} | "
        f"train rows={len(train_data)} | held-out rows={len(test_data)}"
    )
    return train_data, test_data


def load_pretrained_node_features(node_embedding_path):
    embedding_df = pd.read_csv(node_embedding_path, index_col=0)
    return {
        int(node_id): row.to_numpy(dtype=np.float32)
        for node_id, row in embedding_df.iterrows()
    }, int(embedding_df.shape[1])


def build_transductive_feature_table(
    feature_data,
    excluded_link_type,
    graph_data=None,
    steps=2,
    alpha=0.5,
    include_query_edges=False,
    known_source_only=False,
):
    if steps < 1:
        raise ValueError("feature_propagation_steps must be at least 1")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("feature_propagation_alpha must be in [0, 1]")

    graph_data = feature_data if graph_data is None else graph_data
    feature_by_node = build_node_feature_table(feature_data)
    all_node_ids = pd.unique(
        pd.concat(
            [
                feature_data["left_node_id"],
                feature_data["right_node_id"],
                graph_data["left_node_id"],
                graph_data["right_node_id"],
            ]
        )
    )
    max_node_id = int(np.max(all_node_ids))
    raw_features = np.zeros((max_node_id + 1, 64), dtype=np.float32)
    has_raw_feature = np.zeros(max_node_id + 1, dtype=bool)
    for node_id, feature in feature_by_node.items():
        raw_features[node_id] = feature
        has_raw_feature[node_id] = True

    auxiliary_data = graph_data[
        (graph_data["exist_label"] == 1) & (graph_data["link_type"] != excluded_link_type)
    ]
    edge_parts = [auxiliary_data[["left_node_id", "right_node_id"]]]
    query_edge_count = 0
    if include_query_edges:
        query_data = feature_data[feature_data["link_type"] == excluded_link_type].drop_duplicates(
            ["left_node_id", "right_node_id", "link_type_id"]
        )
        edge_parts.append(query_data[["left_node_id", "right_node_id"]])
        query_edge_count = len(query_data)
    directed_edges = pd.concat(edge_parts, ignore_index=True).to_numpy(dtype=np.int64)
    directed_edges = np.concatenate([directed_edges, directed_edges[:, ::-1]], axis=0)
    src, dst = directed_edges[:, 0], directed_edges[:, 1]
    if known_source_only:
        known_message_mask = has_raw_feature[src]
        src, dst = src[known_message_mask], dst[known_message_mask]
        print(
            "Feature-aware propagation: "
            f"kept directed messages with source features={len(src)} / {len(directed_edges)}"
        )
    degree = np.bincount(dst, minlength=max_node_id + 1).astype(np.float32)

    propagated = raw_features.copy()
    for _ in range(steps):
        neighbor_sum = np.zeros_like(propagated)
        np.add.at(neighbor_sum, dst, propagated[src])
        neighbor_mean = neighbor_sum / np.maximum(degree[:, None], 1.0)
        neighbor_mean[degree == 0] = raw_features[degree == 0]
        propagated = (1.0 - alpha) * raw_features + alpha * neighbor_mean

    print(
        f"Transductive feature graph: excluded relation={excluded_link_type} | "
        f"positive auxiliary edges={len(auxiliary_data)} | unlabeled target queries={query_edge_count} | "
        f"steps={steps} | alpha={alpha:.2f}"
    )
    return {int(node_id): propagated[int(node_id)] for node_id in all_node_ids}


def convert_to_tensors(data, device=DEVICE):
    left_node_ids = data["left_node_id"].values
    right_node_ids = data["right_node_id"].values
    link_type_ids = data["link_type_id"].values
    edge_label_values = data["exist_label"].values

    left_array = np.vstack([parse_feature_string(s) for s in data["left_feature"].values])
    right_array = np.vstack([parse_feature_string(s) for s in data["right_feature"].values])

    left_tensor = torch.tensor(left_array, dtype=torch.float).T.to(device)
    right_tensor = torch.tensor(right_array, dtype=torch.float).T.to(device)
    edge_index = torch.tensor(np.array([left_node_ids, right_node_ids]), dtype=torch.long).to(device)
    edge_type = torch.tensor(np.array(link_type_ids), dtype=torch.long).to(device)
    edge_label = torch.tensor(edge_label_values, dtype=torch.long).to(device)
    edge_label_index = edge_index
    return edge_index, edge_type, edge_label, edge_label_index, left_tensor, right_tensor


def build_mdnt_bridge_feature_maps(support_data):
    drug_diseases = {}
    protein_diseases = {}
    drug_neighbors = {}
    protein_neighbors = {}
    disease_frequency = {}

    def add_neighbor(mapping, key, value):
        mapping.setdefault(key, set()).add(value)

    for row in support_data.itertuples(index=False):
        link_type = str(row.link_type)
        left = (str(row.left_node_type).lower(), str(row.left_node_dan))
        right = (str(row.right_node_type).lower(), str(row.right_node_dan))
        if link_type == "drug_disease":
            drug = left if left[0] == "drug" else right
            disease = str(row.right_node_dan if left[0] == "drug" else row.left_node_dan)
            drug_diseases.setdefault(drug, set()).add(disease)
            disease_frequency[disease] = disease_frequency.get(disease, 0) + 1
        elif link_type == "protein_disease":
            protein = left if left[0] == "protein" else right
            disease = str(row.right_node_dan if left[0] == "protein" else row.left_node_dan)
            protein_diseases.setdefault(protein, set()).add(disease)
            disease_frequency[disease] = disease_frequency.get(disease, 0) + 1
        elif link_type == "drug_drug":
            add_neighbor(drug_neighbors, left, right)
            add_neighbor(drug_neighbors, right, left)
        elif link_type == "protein_protein":
            add_neighbor(protein_neighbors, left, right)
            add_neighbor(protein_neighbors, right, left)

    return drug_diseases, protein_diseases, drug_neighbors, protein_neighbors, disease_frequency


def compute_mdnt_bridge_features(data, support_data, target_link_type):
    feature_dim = 8
    if support_data is None or target_link_type != "drug_protein":
        return np.zeros((len(data), feature_dim), dtype=np.float32)

    (
        drug_diseases,
        protein_diseases,
        drug_neighbors,
        protein_neighbors,
        disease_frequency,
    ) = build_mdnt_bridge_feature_maps(support_data)

    def expanded_drug_diseases(drug):
        diseases = set(drug_diseases.get(drug, set()))
        for neighbor in drug_neighbors.get(drug, set()):
            diseases.update(drug_diseases.get(neighbor, set()))
        return diseases

    def expanded_protein_diseases(protein):
        diseases = set(protein_diseases.get(protein, set()))
        for neighbor in protein_neighbors.get(protein, set()):
            diseases.update(protein_diseases.get(neighbor, set()))
        return diseases

    features = np.zeros((len(data), feature_dim), dtype=np.float32)
    for idx, row in enumerate(data.itertuples(index=False)):
        if str(row.link_type) != target_link_type:
            continue
        left = (str(row.left_node_type).lower(), str(row.left_node_dan))
        right = (str(row.right_node_type).lower(), str(row.right_node_dan))
        if left[0] == "drug" and right[0] == "protein":
            drug, protein = left, right
        elif left[0] == "protein" and right[0] == "drug":
            drug, protein = right, left
        else:
            continue

        drug_set = drug_diseases.get(drug, set())
        protein_set = protein_diseases.get(protein, set())
        shared = drug_set.intersection(protein_set)
        union = drug_set.union(protein_set)
        min_degree = min(len(drug_set), len(protein_set))
        adamic = sum(1.0 / np.log2(disease_frequency[disease] + 1.0) for disease in shared)

        expanded_drug_set = expanded_drug_diseases(drug)
        expanded_protein_set = expanded_protein_diseases(protein)
        expanded_shared = expanded_drug_set.intersection(expanded_protein_set)
        expanded_union = expanded_drug_set.union(expanded_protein_set)

        features[idx] = np.array(
            [
                np.log1p(len(shared)),
                len(shared) / len(union) if union else 0.0,
                len(shared) / min_degree if min_degree else 0.0,
                np.log1p(adamic),
                np.log1p(len(drug_set)),
                np.log1p(len(protein_set)),
                np.log1p(len(expanded_shared)),
                len(expanded_shared) / len(expanded_union) if expanded_union else 0.0,
            ],
            dtype=np.float32,
        )
    return features


def attach_bridge_features(graph, source_data, support_data, target_link_type, device=DEVICE):
    bridge_features = compute_mdnt_bridge_features(source_data, support_data, target_link_type)
    graph.bridge_features = torch.tensor(bridge_features, dtype=torch.float, device=device)
    return graph


def create_support_data(data, device=DEVICE):
    edge_index = torch.tensor(
        np.array([data["left_node_id"].values, data["right_node_id"].values]),
        dtype=torch.long,
        device=device,
    )
    edge_type = torch.tensor(data["link_type_id"].values, dtype=torch.long, device=device)
    return Data(edge_index=edge_index, edge_type=edge_type).to(device)


def disease_bridge_seed_edges(data, per_type_budget, rng):
    required_relations = ("drug_disease", "protein_disease")
    if not set(required_relations).issubset(set(data["link_type"].unique())):
        return {}, 0

    relation_groups = {}
    degrees = []
    for relation in required_relations:
        group = data[data["link_type"] == relation].copy()
        group["_bridge_disease_id"] = np.where(
            group["left_node_type"].eq("disease"),
            group["left_node_id"],
            group["right_node_id"],
        )
        relation_groups[relation] = group
        degrees.append(group.groupby("_bridge_disease_id").size())

    common_diseases = degrees[0].index.intersection(degrees[1].index)
    if len(common_diseases) > per_type_budget:
        bridge_score = degrees[0].loc[common_diseases] * degrees[1].loc[common_diseases]
        common_diseases = bridge_score.nlargest(per_type_budget).index

    seeded = {}
    for relation, group in relation_groups.items():
        candidates = group[group["_bridge_disease_id"].isin(common_diseases)]
        selected = candidates.groupby("_bridge_disease_id", group_keys=False).sample(
            n=1,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        seeded[relation] = selected.drop(columns="_bridge_disease_id")
    return seeded, len(common_diseases)


def focus_disease_bridge_edges(data, per_type_budget, rng, disease_limit):
    required_relations = ("drug_disease", "protein_disease")
    if not set(required_relations).issubset(set(data["link_type"].unique())):
        return {}, 0

    relation_groups = {}
    degrees = []
    for relation in required_relations:
        group = data[data["link_type"] == relation].copy()
        group["_bridge_disease_id"] = np.where(
            group["left_node_type"].eq("disease"),
            group["left_node_id"],
            group["right_node_id"],
        )
        relation_groups[relation] = group
        degrees.append(group.groupby("_bridge_disease_id").size())

    common_diseases = degrees[0].index.intersection(degrees[1].index)
    bridge_score = degrees[0].loc[common_diseases] * degrees[1].loc[common_diseases]
    focused_diseases = bridge_score.nlargest(min(disease_limit, len(bridge_score))).index
    focused_parts = {}
    for relation, group in relation_groups.items():
        focus = group[group["_bridge_disease_id"].isin(focused_diseases)].drop(columns="_bridge_disease_id")
        if len(focus) >= per_type_budget:
            focus = focus.sample(n=per_type_budget, random_state=int(rng.integers(0, 2**31 - 1)))
        else:
            remaining = group.drop(index=focus.index).drop(columns="_bridge_disease_id")
            focus = pd.concat(
                [
                    focus,
                    remaining.sample(
                        n=min(per_type_budget - len(focus), len(remaining)),
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    ),
                ]
            )
        focused_parts[relation] = focus
    return focused_parts, len(focused_diseases)


def sample_support_edges(
    data,
    target_node_ids,
    max_edges,
    random_state=42,
    sampling_mode="balanced",
    bridge_disease_limit=200,
):
    if not max_edges or len(data) <= max_edges:
        return data
    if sampling_mode not in {"balanced", "bridge", "bridge_focus"}:
        raise ValueError("support_sampling_mode must be one of: balanced, bridge, bridge_focus")
    if bridge_disease_limit < 1:
        raise ValueError("support_bridge_disease_limit must be positive")

    rng = np.random.default_rng(random_state)
    per_type_budget = max(1, max_edges // data["link_type"].nunique())
    bridge_seeded_parts = {}
    if sampling_mode == "bridge":
        bridge_seeded_parts, bridge_disease_count = disease_bridge_seed_edges(data, per_type_budget, rng)
        print(f"Bridge-preserving support sampling: seeded shared diseases={bridge_disease_count}")
    elif sampling_mode == "bridge_focus":
        bridge_seeded_parts, bridge_disease_count = focus_disease_bridge_edges(
            data,
            per_type_budget,
            rng,
            bridge_disease_limit,
        )
        print(f"Bridge-focused support sampling: focused shared diseases={bridge_disease_count}")
    sampled_parts = []

    for link_type, group in data.groupby("link_type", sort=False):
        if sampling_mode == "bridge_focus" and link_type in bridge_seeded_parts:
            sampled_parts.append(bridge_seeded_parts[link_type])
            continue
        if len(group) <= per_type_budget:
            sampled_parts.append(group)
            continue

        seeded = bridge_seeded_parts.get(link_type, group.iloc[0:0])
        remainder = group.drop(index=seeded.index)
        remainder_budget = per_type_budget - len(seeded)
        touches_target = remainder["left_node_id"].isin(target_node_ids) | remainder["right_node_id"].isin(target_node_ids)
        priority = remainder[touches_target]
        background = remainder[~touches_target]
        priority_budget = min(len(priority), int(remainder_budget * 0.8))
        background_budget = remainder_budget - priority_budget

        selected_parts = [seeded] if len(seeded) else []
        if priority_budget > 0:
            selected_parts.append(priority.sample(n=priority_budget, random_state=int(rng.integers(0, 2**31 - 1))))
        if background_budget > 0 and len(background) > 0:
            selected_parts.append(
                background.sample(
                    n=min(background_budget, len(background)),
                    random_state=int(rng.integers(0, 2**31 - 1)),
                )
            )
        selected = pd.concat(selected_parts) if selected_parts else group.iloc[0:0]
        shortfall = per_type_budget - len(selected)
        if shortfall > 0:
            remaining = group.drop(index=selected.index)
            selected = pd.concat(
                [
                    selected,
                    remaining.sample(
                        n=min(shortfall, len(remaining)),
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    ),
                ]
            )
        sampled_parts.append(selected)

    sampled = pd.concat(sampled_parts, ignore_index=True)
    if len(sampled) < max_edges:
        remaining = data.drop(index=pd.concat(sampled_parts).index, errors="ignore")
        if len(remaining) > 0:
            sampled = pd.concat(
                [
                    sampled,
                    remaining.sample(
                        n=min(max_edges - len(sampled), len(remaining)),
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    ),
                ],
                ignore_index=True,
            )
    if len(sampled) > max_edges:
        sampled = sampled.sample(n=max_edges, random_state=random_state)
    return sampled


def remap_support_to_label_nodes(support_df, label_df):
    left_nodes = label_df[["left_node_id", "left_node_type", "left_node_dan"]].rename(
        columns={"left_node_id": "node_id", "left_node_type": "node_type", "left_node_dan": "node_dan"}
    )
    right_nodes = label_df[["right_node_id", "right_node_type", "right_node_dan"]].rename(
        columns={"right_node_id": "node_id", "right_node_type": "node_type", "right_node_dan": "node_dan"}
    )
    label_nodes = pd.concat([left_nodes, right_nodes]).drop_duplicates(["node_type", "node_dan"])
    node_map = {
        (row.node_type, row.node_dan): int(row.node_id)
        for row in label_nodes.itertuples(index=False)
    }
    next_id = int(label_nodes["node_id"].max()) + 1

    def get_node_id(node_type, node_dan):
        nonlocal next_id
        key = (node_type, node_dan)
        if key not in node_map:
            node_map[key] = next_id
            next_id += 1
        return node_map[key]

    support_df = support_df.copy()
    support_df["left_node_id"] = [
        get_node_id(node_type, node_dan)
        for node_type, node_dan in zip(support_df["left_node_type"], support_df["left_node_dan"])
    ]
    support_df["right_node_id"] = [
        get_node_id(node_type, node_dan)
        for node_type, node_dan in zip(support_df["right_node_type"], support_df["right_node_dan"])
    ]
    return support_df


def load_support_data(support_dataset_path, target_link_type, split_mode, support_include_link_types=None):
    support_df = pd.read_csv(support_dataset_path, low_memory=False)
    if "link_type" not in support_df.columns and "link_type_name" in support_df.columns:
        support_df = support_df.rename(columns={"link_type_name": "link_type"})
    required_columns = {
        "left_node_id",
        "left_node_type",
        "left_node_dan",
        "right_node_id",
        "right_node_type",
        "right_node_dan",
        "link_type",
        "link_type_id",
    }
    missing = required_columns.difference(support_df.columns)
    if missing:
        raise ValueError(f"Support dataset is missing required columns: {sorted(missing)}")
    support_df = support_df.copy()
    support_df["left_node_type"] = support_df["left_node_type"].astype(str).str.lower()
    support_df["right_node_type"] = support_df["right_node_type"].astype(str).str.lower()
    if "exist_label" not in support_df.columns:
        support_df["exist_label"] = 1
    if split_mode == "zero_shot":
        target_count = int((support_df["link_type"] == target_link_type).sum())
        support_df = support_df[support_df["link_type"] != target_link_type].copy()
        print(
            f"Strict support graph audit: removed target relation={target_link_type} | "
            f"excluded support edges={target_count} | remaining auxiliary edges={len(support_df)}"
        )
    return filter_support_link_types(support_df, support_include_link_types)


def filter_support_link_types(support_df, support_include_link_types=None):
    if support_include_link_types:
        included = set(support_include_link_types)
        unknown = included.difference(set(support_df["link_type"].unique()))
        if unknown:
            raise ValueError(f"Requested support relation(s) are unavailable after zero-shot filtering: {sorted(unknown)}")
        support_df = support_df[support_df["link_type"].isin(included)].copy()
        print(
            "Auxiliary support relation filter: "
            f"included={sorted(included)} | remaining edges={len(support_df)}"
        )
    return support_df


def split_train_val_test(
    dataset_path,
    dataset_name,
    random_state=42,
    device=DEVICE,
    split_mode="zero_shot",
    canonicalize_node_ids=False,
    node_embedding_path=None,
    support_dataset_path=None,
    support_max_edges=0,
    support_sampling_seed=None,
    support_sampling_mode="balanced",
    support_bridge_disease_limit=200,
    support_include_link_types=None,
    selection_link_types=None,
    node_feature_init=False,
    transductive_feature_init=False,
    transductive_feature_fusion="replace",
    transductive_feature_graph_mode="context",
    feature_propagation_known_source_only=False,
    feature_propagation_steps=2,
    feature_propagation_alpha=0.5,
    transductive_query_edges=False,
    transductive_query_support=False,
    bridge_features=False,
    clean_auxiliary_labels_enabled=False,
    grouped_pair_split=False,
):
    dataset_name = dataset_name.upper()
    if dataset_name == "MNDT":
        dataset_name = "MDNT"
    if dataset_name not in TEST_LINK_TYPES:
        valid_names = "MDNT, MDNO"
        raise ValueError(f"Invalid dataset name: {dataset_name}. Expected one of: {valid_names}")
    if split_mode not in {"zero_shot", "random"}:
        raise ValueError("split_mode must be either 'zero_shot' or 'random'")
    feature_init_modes = sum(bool(value) for value in [node_feature_init, transductive_feature_init, node_embedding_path])
    if feature_init_modes > 1:
        raise ValueError("--node_feature_init, --transductive_feature_init, and --node_embedding_file are mutually exclusive")
    if transductive_feature_init and split_mode != "zero_shot":
        raise ValueError("--transductive_feature_init is intended only for strict zero_shot runs")
    if transductive_query_edges and not transductive_feature_init:
        raise ValueError("--transductive_query_edges requires --transductive_feature_init")
    if transductive_query_support and split_mode != "zero_shot":
        raise ValueError("--transductive_query_support is intended only for strict zero_shot runs")
    if transductive_query_support and not support_dataset_path:
        raise ValueError("--transductive_query_support requires --support_data_file")
    if transductive_feature_fusion not in {"replace", "concat"}:
        raise ValueError("transductive_feature_fusion must be either 'replace' or 'concat'")
    if transductive_feature_graph_mode not in {"context", "full_context", "strict_full_context"}:
        raise ValueError("transductive_feature_graph_mode must be one of: context, full_context, strict_full_context")
    if transductive_feature_graph_mode in {"full_context", "strict_full_context"} and not support_dataset_path:
        raise ValueError("--transductive_feature_graph_mode full_context/strict_full_context requires --support_data_file")

    df = pd.read_csv(dataset_path)
    if canonicalize_node_ids:
        df = canonicalize_node_ids_by_semantics(df)
    strict_full_support_df = None
    support_df = None
    if support_dataset_path:
        strict_full_support_df = load_support_data(
            support_dataset_path,
            TEST_LINK_TYPES[dataset_name],
            split_mode,
        )
        strict_full_support_df = remap_support_to_label_nodes(strict_full_support_df, df)
        support_df = filter_support_link_types(strict_full_support_df, support_include_link_types)
    if clean_auxiliary_labels_enabled:
        if strict_full_support_df is None:
            raise ValueError("--clean_auxiliary_labels requires --support_data_file")
        df = clean_auxiliary_labels(df, strict_full_support_df, TEST_LINK_TYPES[dataset_name])

    if split_mode == "zero_shot":
        test_link_type = TEST_LINK_TYPES[dataset_name]
        train_val_data = df[df["link_type"] != test_link_type]
        test_data = df[df["link_type"] == test_link_type]
        if (train_val_data["link_type"] == test_link_type).any() or not (test_data["link_type"] == test_link_type).all():
            raise RuntimeError("Strict zero-shot split audit failed: target relation is not isolated in the test set")
        print(
            f"Strict zero-shot split: target relation={test_link_type} | "
            f"train/val target edges=0 | test target edges={len(test_data)}"
        )
    else:
        if grouped_pair_split:
            train_val_data, test_data = grouped_pair_train_test_split(df, test_size=0.2, random_state=random_state)
        else:
            train_val_data, test_data = train_test_split(
                df,
                test_size=0.2,
                random_state=random_state,
                stratify=df[["link_type", "exist_label"]],
            )

    if grouped_pair_split:
        train_data, val_data = grouped_pair_train_test_split(
            train_val_data,
            test_size=0.1,
            random_state=random_state,
        )
    else:
        train_data, val_data = train_test_split(
            train_val_data,
            test_size=0.1,
            random_state=random_state,
            stratify=train_val_data[["link_type", "exist_label"]],
        )
    print(f"-----{len(train_data)} train samples")
    selection_val_data = val_data
    if selection_link_types:
        selected_relations = set(selection_link_types)
        unavailable = selected_relations.difference(set(train_val_data["link_type"].unique()))
        if unavailable:
            raise ValueError(f"Requested validation relation(s) are unavailable outside the target test type: {sorted(unavailable)}")
        selection_val_data = val_data[val_data["link_type"].isin(selected_relations)].copy()
        if selection_val_data.empty:
            raise ValueError("--selection_link_types produced an empty validation subset")
        print(
            "Selection validation relation filter: "
            f"included={sorted(selected_relations)} | selection edges={len(selection_val_data)}"
        )

    train_tensors = convert_to_tensors(train_data, device=device)
    val_tensors = convert_to_tensors(val_data, device=device)
    selection_val_tensors = convert_to_tensors(selection_val_data, device=device)
    test_tensors = convert_to_tensors(test_data, device=device)
    train_val_positive_data = train_val_data[train_val_data["exist_label"] == 1]
    full_positive_data = df[df["exist_label"] == 1]
    train_val_support_tensors = convert_to_tensors(train_val_positive_data, device=device)
    full_support_tensors = convert_to_tensors(full_positive_data, device=device)
    context_support_graph = None
    full_context_support_graph = None
    context_positive_data = None
    if support_df is not None:
        support_positive_data = support_df[support_df["exist_label"] == 1]
        target_rows = df[df["link_type"] == TEST_LINK_TYPES[dataset_name]]
        target_node_ids = set(pd.concat([target_rows["left_node_id"], target_rows["right_node_id"]]))
        sampling_seed = random_state if support_sampling_seed is None else support_sampling_seed
        support_positive_data = sample_support_edges(
            support_positive_data,
            target_node_ids,
            support_max_edges,
            random_state=sampling_seed,
            sampling_mode=support_sampling_mode,
            bridge_disease_limit=support_bridge_disease_limit,
        )
        if support_max_edges and len(support_df) > support_max_edges:
            print(f"External support sampling: max_edges={support_max_edges} | random_state={sampling_seed}")
        full_context_support_graph = create_support_data(support_positive_data, device=device)
        context_positive_data = support_positive_data
        context_graph_data = context_positive_data
        if transductive_query_support:
            target_queries = df[df["link_type"] == TEST_LINK_TYPES[dataset_name]].drop_duplicates(
                ["left_node_id", "right_node_id", "link_type_id"]
            )
            context_graph_data = pd.concat([context_graph_data, target_queries], ignore_index=True)
            print(
                "Transductive query support: "
                f"unlabeled target query edges={len(target_queries)} | no exist_label read for support construction"
            )
        context_support_graph = create_support_data(context_graph_data, device=device)

    train_graph = create_data_object(*train_tensors, device=device)
    val_graph = create_data_object(*val_tensors, device=device)
    selection_val_graph = create_data_object(*selection_val_tensors, device=device)
    test_graph = create_data_object(*test_tensors, device=device)
    train_val_support_graph = create_data_object(*train_val_support_tensors, device=device)
    full_support_graph = create_data_object(*full_support_tensors, device=device)

    node_source = df if context_positive_data is None else pd.concat([df, context_positive_data], ignore_index=True)
    all_unique_node_ids = pd.unique(pd.concat([node_source["left_node_id"], node_source["right_node_id"]]))
    print(f"The total number of nodes is: {len(all_unique_node_ids)}")

    node_types = pd.unique(pd.concat([node_source["left_node_type"], node_source["right_node_type"]]))
    edge_types = pd.unique(df["link_type"])
    print(f"Unique node types: {len(node_types)} \n{node_types}")
    print(f"Unique edge types: {len(edge_types)} \n{edge_types}")

    bridge_feature_dim = 0
    if bridge_features:
        bridge_source = strict_full_support_df if strict_full_support_df is not None else train_val_positive_data
        train_graph = attach_bridge_features(train_graph, train_data, bridge_source, TEST_LINK_TYPES[dataset_name], device=device)
        val_graph = attach_bridge_features(val_graph, val_data, bridge_source, TEST_LINK_TYPES[dataset_name], device=device)
        selection_val_graph = attach_bridge_features(
            selection_val_graph,
            selection_val_data,
            bridge_source,
            TEST_LINK_TYPES[dataset_name],
            device=device,
        )
        test_graph = attach_bridge_features(test_graph, test_data, bridge_source, TEST_LINK_TYPES[dataset_name], device=device)
        bridge_feature_dim = int(test_graph.bridge_features.size(1))
        print(f"Bridge pair features: enabled | dim={bridge_feature_dim} | source_edges={len(bridge_source)}")

    feature_by_node = build_node_feature_table(df) if node_feature_init else None
    pretrained_features = None
    pretrained_feature_size = None
    if node_embedding_path:
        pretrained_features, pretrained_feature_size = load_pretrained_node_features(node_embedding_path)
        print(
            f"Pretrained node initialization: embedding dimensions={pretrained_feature_size} | "
            f"available node IDs={len(pretrained_features)}"
        )
    transductive_features = None
    if transductive_feature_init:
        feature_graph_data = context_positive_data
        if transductive_feature_graph_mode == "full_context":
            feature_graph_data = support_df[support_df["exist_label"] == 1]
            print(
                "Transductive feature graph source: full filtered external context | "
                f"positive non-target edges={len(feature_graph_data)}"
            )
        elif transductive_feature_graph_mode == "strict_full_context":
            feature_graph_data = strict_full_support_df[strict_full_support_df["exist_label"] == 1]
            print(
                "Transductive feature graph source: strict full external context | "
                f"positive non-target edges={len(feature_graph_data)}"
            )
        transductive_features = build_transductive_feature_table(
            df,
            TEST_LINK_TYPES[dataset_name],
            graph_data=feature_graph_data,
            steps=feature_propagation_steps,
            alpha=feature_propagation_alpha,
            include_query_edges=transductive_query_edges,
            known_source_only=feature_propagation_known_source_only,
        )
    init_x = []
    init_sizes = []
    for node_type in node_types:
        nodes_left = node_source[node_source["left_node_type"] == node_type]["left_node_id"]
        nodes_right = node_source[node_source["right_node_type"] == node_type]["right_node_id"]
        nodes = pd.concat([nodes_left, nodes_right]).unique()
        node_ids = torch.tensor(nodes, dtype=torch.long, device=device)
        if node_feature_init:
            features = np.vstack([feature_by_node.get(int(node_id), np.zeros(64, dtype=float)) for node_id in nodes])
            init_x.append((node_ids, torch.tensor(features, dtype=torch.float, device=device)))
            init_sizes.append(64)
        elif node_embedding_path:
            features = np.vstack(
                [pretrained_features.get(int(node_id), np.zeros(pretrained_feature_size, dtype=float)) for node_id in nodes]
            )
            init_x.append((node_ids, torch.tensor(features, dtype=torch.float, device=device)))
            init_sizes.append(pretrained_feature_size)
        elif transductive_feature_init:
            features = np.vstack([transductive_features[int(node_id)] for node_id in nodes])
            features_tensor = torch.tensor(features, dtype=torch.float, device=device)
            if transductive_feature_fusion == "concat":
                features_tensor = torch.cat([torch.eye(len(nodes), device=device), features_tensor], dim=1)
                init_sizes.append(len(nodes) + 64)
            else:
                init_sizes.append(64)
            init_x.append((node_ids, features_tensor))
        else:
            init_x.append((node_ids, torch.eye(len(nodes), device=device)))
            init_sizes.append(len(nodes))

    return DatasetBundle(
        train_data=train_graph,
        val_data=val_graph,
        selection_val_data=selection_val_graph,
        test_data=test_graph,
        train_val_support_data=train_val_support_graph,
        full_support_data=full_support_graph,
        context_support_data=context_support_graph,
        full_context_support_data=full_context_support_graph,
        init_x=init_x,
        init_sizes=init_sizes,
        num_relations=int(df["link_type_id"].max()) + 1,
        node_types=node_types,
        edge_types=edge_types,
        bridge_feature_dim=bridge_feature_dim,
    )
