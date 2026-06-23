# MJGRL

**Zero-shot Prediction of Novel Drug-Target Interactions via Multi-task Joint Graph Representation Learning Framework**

## 📝 Abstract

Drug-target interaction (DTI) prediction plays a critical role in efficiently identifying novel therapeutic indications for existing drugs through the discovery of potential drug-target interactions. However, existing methods often struggle in zero-shot scenarios, where they must generalize from available interactions to entirely unseen DTIs. To address this challenge, we propose **Multi-task Joint Graph Representation Learning (MJGRL)**, a method specifically designed to enable zero-shot DTI prediction by jointly optimizing multiple distinct yet interrelated learning tasks, without relying on any known DTI data. Given a heterogeneous biomedical network that includes various types of biomolecular interactions but excludes DTIs, MJGRL first learns interaction representations by incorporating biological knowledge of the associated biomolecules through a link representation learning task. It then introduces a type-invariant learning task to capture shared features that are consistent and generalizable across diverse interaction types. Concurrently, a type-specific learning task is employed to extract unique features using a Mixture of Experts framework combined with contrastive learning. To enhance feature disentanglement, MJGRL explicitly amplifies the differences between type-invariant and type-specific representations via an orthogonality constraint, thereby enabling effective zero-shot DTI prediction. Extensive experiments demonstrate that MJGRL outperforms existing state-of-the-art methods in zero-shot DTI prediction on benchmark datasets.

## 🧩 Overall Workflow

The workflow of **MJGRL** is shown in Figure 1. MJGRL consists of four sequential and closely connected tasks: (i) **link representation learning**, which extracts link representations from the heterogeneous biomedical network and provides the basic interaction features for subsequent modules; (ii) **type-invariant learning**, which employs adversarial training to capture transferable representations shared across different interaction types, thereby enhancing cross-type generalization; (iii) **type-specific learning**, which utilizes a MoE framework coupled with contrastive learning to preserve discriminative representations specific to each interaction type; and (iv) **DTI prediction**, which integrates the type-invariant and type-specific representations and imposes an orthogonality constraint to reduce redundancy and promote feature disentanglement before the final prediction.

<p align="center">
  <img src="./figures/architecture.png" width="1000">
</p>


<p align="center">
  <b>Figure 1.</b> Overall workflow of MJGRL.
</p>

## 📁 Repository Structure

```text
.
├── main.py                 # Main entry point
├── data_loader.py          # Dataset loading, zero-shot split, support graph construction
├── models.py               # RGCN, type-invariant/type-specific modules, MoE experts
├── trainer.py              # Training and evaluation loop
├── metrics.py              # AUC, AUPR, ACC, Precision, Recall, F1
├── utils.py
├── config.py
├── data/
│   ├── Luo/                # MDNT
│   └── Liu/                # MDNO
├── run_mdnt.sh             # Example command for MDNT
├── run_mdno.sh             # Example command for MDNO
└── requirements.txt
```

## 🌟 Dataset Statistics

| Dataset | Interaction type  | Nodes | Interactions |
| ------- | ----------------- | ----- | ------------ |
| MDNT    | Drug-Drug         | 572   | 10,036       |
| MDNT    | Protein-Disease   | 5,163 | 1,596,745    |
| MDNT    | Protein-Protein   | 1,261 | 7,363        |
| MDNT    | Drug-Side-effect  | 4,536 | 80,164       |
| MDNT    | Drug-Disease      | 5,890 | 199,214      |
| MDNT    | Drug-Protein      | 973   | 1,923        |
| MDNO    | Drug-Drug         | 812   | 331,308      |
| MDNO    | Drug-Enzyme       | 1,055 | 5,992        |
| MDNO    | Drug-Pathway      | 1,148 | 23,492       |
| MDNO    | Drug-Substructure | 1,460 | 209,798      |
| MDNO    | Drug-Target       | 2,174 | 8,630        |

In the zero-shot setting, the DTI relation is removed from the training graph and used only for final evaluation. Specifically, `Drug-Protein` is held out for MDNT, and `Drug-Target` is held out for MDNO. The model is trained only on auxiliary non-DTI relations.

## ⚙️ Installation

Create a Python environment and install the dependencies:

```bash
conda create -n mjgrl python=3.10 -y
conda activate mjgrl
pip install -r requirements.txt
```

If the default PyTorch/PyG wheels do not match your CUDA version, install PyTorch and PyTorch Geometric following their official installation instructions, then install the remaining packages from `requirements.txt`.

## 🤖 BERT Checkpoint

The code expects a local BERT checkpoint path specified by `--bert_path`. By default, the example scripts use:

```text
./bert-base-uncased
```

Please download `bert-base-uncased` from HuggingFace and place it under this directory, or modify `--bert_path` to point to your local checkpoint. The processed datasets already contain node features used by the main experiments; the BERT path is kept for model initialization compatibility.

## 🚀 Usage

Run MDNT:

```bash
bash run_mdnt.sh
```

Run MDNO:

```bash
bash run_mdno.sh
```

Results are written to the `output/` directory. Model checkpoints are written to the `models/` directory.

## 🔬 Main Protocol

The default scripts follow the relation-level zero-shot protocol:

- Remove the target DTI relation from the training graph.
- Train MJGRL only with auxiliary non-DTI relations.
- Use the held-out DTI relation only for final testing.
- Repeat experiments 10 times and report mean ± standard deviation.

## 📌 Notes

- `data/Luo/` corresponds to MDNT.
- `data/Liu/` corresponds to MDNO.
