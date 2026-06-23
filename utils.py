import os
import random

import numpy as np
import torch


def setup_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def append_final_results(output_path, dataset_name, start_time, end_time, metrics):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Start Time: {start_time}\n")
        f.write(f"End Time: {end_time}\n")
        for name in ["auc", "aupr", "acc", "precision", "recall", "f1"]:
            mean_value, std_value = metrics[name]
            f.write(f"Final Test {name.upper()}: {mean_value:.4f} ± {std_value:.4f}\n")
