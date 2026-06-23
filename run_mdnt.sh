#!/usr/bin/env bash
set -euo pipefail

python main.py \
  --datasets MDNT \
  --data_root ./data \
  --bert_path ./bert-base-uncased \
  --data_file dataset.csv \
  --support_data_file Final.csv \
  --support_graph_mode context \
  --support_max_edges 50000 \
  --support_sampling_seed 42 \
  --split_mode zero_shot \
  --transductive_feature_init \
  --feature_propagation_steps 1 \
  --feature_propagation_alpha 0.25 \
  --bidirectional_support \
  --bridge_features \
  --bridge_prior_weights 0,0.55035096,0.5103022,0,0,-0.07598148,0,0.160914892 \
  --transductive_feature_fusion replace \
  --moe_routing uniform \
  --epochs 500 \
  --patience 30 \
  --repeat_time 10 \
  --selection_metric auc \
  --threshold_strategy known_prevalence \
  --target_positive_rate 0.55 \
  --shared_loss_weight 1.0 \
  --type_loss_weight 1.0 \
  --specific_loss_weight 1.0 \
  --expert_loss_weight 1.0 \
  --expert_diversity_weight 1.0 \
  --orthogonality_loss_weight 1.0 \
  --gate_balance_weight 1.0 \
  --output_path ./output/mdnt_results.txt
