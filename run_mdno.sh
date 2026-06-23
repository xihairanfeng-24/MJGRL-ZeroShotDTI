#!/usr/bin/env bash
set -euo pipefail

python main.py \
  --datasets MDNO \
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
  --transductive_feature_fusion concat \
  --moe_routing soft \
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
  --output_path ./output/mdno_results.txt
