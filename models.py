from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch_geometric.nn import RGCNConv
from transformers import BertModel, BertTokenizer

from config import DEVICE


@dataclass
class ModelOutput:
    prediction_logits: torch.Tensor
    main_logits: torch.Tensor
    shared_logits: torch.Tensor
    type_logits: torch.Tensor
    expert_logits: list
    specific_logits: torch.Tensor
    ortho_loss: torch.Tensor
    gate_weights: torch.Tensor


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


class RGCN_LP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_relations,
        num_experts,
        init_sizes,
        bert_path="./bert-base-uncased",
        moe_routing="soft",
        rgcn_dropout=0.3,
        prediction_blend=0.0,
        routing_temperature=1.0,
        routing_uniform_prior=0.0,
        graph_embedding_scale=1.0,
        bridge_feature_dim=0,
        bridge_hidden_dim=0,
        bridge_prior_weight=0.0,
        bridge_prior_index=7,
        bridge_prior_weights=None,
    ):
        super(RGCN_LP, self).__init__()
        if moe_routing not in {"soft", "uniform", "dynamic"}:
            raise ValueError("moe_routing must be one of: soft, uniform, dynamic")
        self.moe_routing = moe_routing
        self.rgcn_dropout = rgcn_dropout
        self.prediction_blend = prediction_blend
        self.routing_temperature = routing_temperature
        self.routing_uniform_prior = routing_uniform_prior
        self.graph_embedding_scale = graph_embedding_scale
        self.bridge_feature_dim = bridge_feature_dim
        self.bridge_hidden_dim = bridge_hidden_dim
        self.bridge_prior_weight = bridge_prior_weight
        self.bridge_prior_index = bridge_prior_index
        if bridge_prior_weights is None:
            self.register_buffer("bridge_prior_weights", None)
        else:
            self.register_buffer("bridge_prior_weights", torch.tensor(bridge_prior_weights, dtype=torch.float))
        self.conv1 = RGCNConv(in_channels, hidden_channels, num_relations=num_relations, num_bases=30)
        self.conv2 = RGCNConv(hidden_channels, out_channels, num_relations=num_relations, num_bases=30)
        self.conv3 = RGCNConv(out_channels, out_channels, num_relations=num_relations, num_bases=30)
        self.lins = nn.ModuleList([nn.Linear(size, in_channels) for size in init_sizes])
        self.norm = nn.LayerNorm(in_channels)

        predictor_input_dim = 8 * out_channels
        if bridge_feature_dim > 0 and bridge_hidden_dim > 0:
            self.bridge_encoder = nn.Sequential(
                nn.LayerNorm(bridge_feature_dim),
                nn.Linear(bridge_feature_dim, bridge_hidden_dim),
                nn.GELU(),
            )
            predictor_input_dim += bridge_hidden_dim
        else:
            self.bridge_encoder = None
        self.main_task_link_prediction = nn.Sequential(
            nn.LayerNorm(predictor_input_dim),
            nn.Linear(predictor_input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
        self.origin_feature_extractor = nn.Sequential(nn.Linear(128, 32))

        self.shared_predictor_classifier = nn.Sequential(
            nn.Linear(predictor_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

        self.discriminative_classifier = nn.Sequential(
            nn.Linear(predictor_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts),
        )

        self.specific_experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(predictor_input_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2),
                )
                for _ in range(num_experts)
            ]
        )
        self.expert_gate = nn.Sequential(
            nn.Linear(predictor_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts),
        )

        self.molecule_fusion = nn.Linear(2048, in_channels)
        self.bert_model = BertModel.from_pretrained(bert_path)
        self.bert_tokenizer = BertTokenizer.from_pretrained(bert_path)
        for param in self.bert_model.embeddings.parameters():
            param.requires_grad = False
        for param in self.bert_model.encoder.layer[:6].parameters():
            param.requires_grad = False

        self.bert_fc = nn.Linear(self.bert_model.config.hidden_size, out_channels)
        self.fc_smile_layer = nn.Linear(256, 64)
        self.fc_protein_layer = nn.Linear(400, 64)
        self.fc_finger_layer = nn.Linear(2048, 64)

    def orthogonality_loss(self, shared, specific):
        shared = shared.view(shared.size(0), -1)
        specific = specific.view(specific.size(0), -1)
        shared_norm = F.normalize(shared, dim=1)
        specific_norm = F.normalize(specific, dim=1)
        cosine_similarity = torch.sum(shared_norm * specific_norm, dim=1)
        return torch.mean(cosine_similarity.pow(2))

    def trans_dimensions(self, xs):
        if xs and isinstance(xs[0], tuple):
            num_nodes = max(int(node_ids.max().item()) for node_ids, _ in xs) + 1
            out_features = self.lins[0].out_features
            x_all = torch.zeros(num_nodes, out_features, device=DEVICE)
            for (node_ids, x), lin in zip(xs, self.lins):
                x_all[node_ids.to(DEVICE)] = lin(x.to(DEVICE))
            return x_all

        res = []
        for x, lin in zip(xs, self.lins):
            res.append(lin(x).to(DEVICE))
        return torch.cat(res, dim=0)

    def multimodal_features(self, data):
        left_features, right_features = data.left_features, data.right_features
        return torch.cat([left_features, right_features], dim=0)

    def encode(self, data, init_x):
        x = self.trans_dimensions(init_x).to(DEVICE)
        edge_index, edge_type = data.edge_index.to(DEVICE), data.edge_type.to(DEVICE)
        x = F.dropout(x, p=self.rgcn_dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.relu(self.conv2(x, edge_index, edge_type))
        x = self.conv3(x, edge_index, edge_type)
        return x

    def decode(self, z, edge_label_index):
        src = z[edge_label_index[0]].to(DEVICE)
        dst = z[edge_label_index[1]].to(DEVICE)
        return torch.cat([src, dst], dim=-1)

    def pair_embeddings(self, z, edge_label_index, data):
        src = z[edge_label_index[0]].to(DEVICE)
        dst = z[edge_label_index[1]].to(DEVICE)
        left_features = data.left_features.T.to(DEVICE)
        right_features = data.right_features.T.to(DEVICE)
        scale = self.graph_embedding_scale
        return torch.cat(
            [
                scale * src,
                scale * dst,
                scale * torch.abs(src - dst),
                scale * (src * dst),
                left_features,
                right_features,
                torch.abs(left_features - right_features),
                left_features * right_features,
            ],
            dim=1,
        )

    def append_bridge_embeddings(self, embeddings, data):
        if self.bridge_encoder is None or not hasattr(data, "bridge_features"):
            return embeddings
        bridge_features = data.bridge_features.to(DEVICE)
        return torch.cat([embeddings, self.bridge_encoder(bridge_features)], dim=1)

    def add_bridge_prior(self, logits, data):
        if not hasattr(data, "bridge_features"):
            return logits
        bridge_features = data.bridge_features.to(DEVICE)
        if self.bridge_prior_weights is not None:
            if self.bridge_prior_weights.numel() != bridge_features.size(1):
                raise ValueError("bridge_prior_weights length must match bridge_features dimension")
            prior = bridge_features @ self.bridge_prior_weights.to(DEVICE)
        else:
            if self.bridge_prior_weight == 0.0:
                return logits
            if self.bridge_prior_index < 0 or self.bridge_prior_index >= bridge_features.size(1):
                raise ValueError("bridge_prior_index is out of range for bridge_features")
            prior = self.bridge_prior_weight * bridge_features[:, self.bridge_prior_index]
        adjusted = logits.clone()
        adjusted[:, 1] = adjusted[:, 1] + prior
        return adjusted

    def route_experts(self, embeddings):
        expert_logits = [expert(embeddings) for expert in self.specific_experts]
        expert_stack = torch.stack(expert_logits, dim=1)
        if self.moe_routing in {"soft", "dynamic"}:
            gate_weights = F.softmax(self.expert_gate(embeddings) / self.routing_temperature, dim=1)
            if self.moe_routing == "dynamic":
                uniform_gate = torch.full_like(gate_weights, 1.0 / gate_weights.size(1))
                gate_weights = (
                    (1.0 - self.routing_uniform_prior) * gate_weights
                    + self.routing_uniform_prior * uniform_gate
                )
        else:
            gate_weights = expert_stack.new_full(
                (expert_stack.size(0), expert_stack.size(1)),
                1.0 / expert_stack.size(1),
            )
        specific_logits = torch.sum(expert_stack * gate_weights.unsqueeze(-1), dim=1)
        return expert_logits, specific_logits, gate_weights

    def forward(self, data, edge_label_index, init_x):
        z = self.encode(data, init_x)
        combined_embeddings = self.pair_embeddings(z, edge_label_index, data)
        combined_embeddings = self.append_bridge_embeddings(combined_embeddings, data)

        shared_logits = self.shared_predictor_classifier(combined_embeddings)
        reverse_embeddings = GradReverse.apply(combined_embeddings, 1.0)
        type_logits = self.discriminative_classifier(reverse_embeddings)
        expert_logits, specific_logits, gate_weights = self.route_experts(combined_embeddings)
        ortho_loss = self.orthogonality_loss(shared_logits, specific_logits)
        main_logits = self.main_task_link_prediction(combined_embeddings)
        prediction_logits = (1.0 - self.prediction_blend) * main_logits + self.prediction_blend * specific_logits
        prediction_logits = self.add_bridge_prior(prediction_logits, data)

        return ModelOutput(
            prediction_logits=prediction_logits,
            main_logits=main_logits,
            shared_logits=shared_logits,
            type_logits=type_logits,
            expert_logits=expert_logits,
            specific_logits=specific_logits,
            ortho_loss=ortho_loss,
            gate_weights=gate_weights,
        )
