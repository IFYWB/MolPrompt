# MolPrompt

**MolPrompt: Improving Multi-modal Molecular Pre-training with Knowledge Prompts**

MolPrompt is a knowledge-enhanced multi-modal molecular pre-training framework for learning transferable molecular representations. The framework combines molecular graph structures, molecular textual descriptions, and physicochemical knowledge prompts within a graph-text contrastive learning paradigm.

The main idea is to convert molecular descriptors into natural-language-style knowledge prompts and introduce these prompts into the molecular graph encoder. In this way, molecular property knowledge can participate in graph representation learning while the learned graph representations are further aligned with molecular descriptions.

## Framework

MolPrompt mainly contains the following components:

- **Knowledge Prompt Construction**: molecular physicochemical descriptors are converted into text-based prompts.
- **Graph Encoder**: Graphormer is used to encode molecular graph structures, with knowledge prompts incorporated into graph representation learning.
- **Text Encoder**: BERT-based models are used to encode molecular descriptions.
- **Cross-modal Contrastive Learning**: molecular graph and text representations are aligned in a shared representation space.

## Quick Start

Before running the code, please prepare the required datasets and pretrained checkpoints and modify the corresponding paths according to your local environment.

### Pre-training

```bash
python main_pretraining.py
```

This script performs graph-text contrastive pre-training with knowledge prompts and saves the learned model checkpoints.

### Molecular Property Prediction

For downstream molecular property prediction, run:

```bash
python main_Mol_pred.py --dataset BBBP
```

Other supported MoleculeNet datasets can be specified through `--dataset`, for example:

```text
BBBP, Tox21, ToxCast, SIDER, ClinTox, MUV, HIV, BACE
```

### Molecular Toxicity Prediction

For molecular toxicity prediction, run:

```bash
python main_Mol_Tox_pred.py --dataset Ames
```

The experiments in the paper include toxicity-related datasets such as:

```text
Ames, hERG, DILI, LD50
```

## Code and Data

### `model/` directory

- `contrastive_GraST_gp.py`: implementation of the main MolPrompt pre-training framework and graph-text contrastive objective.
- `graphormer_0313.py`: Graphormer-based molecular graph encoder and prompt-guided graph representation learning.
- `bert.py`: BERT-based molecular description encoder.
- `prompt_encoder.py`: encoder for molecular knowledge prompts.

### `data_provider/` directory

Contains dataset loading, preprocessing, batching, and collator utilities used during molecular graph-text pre-training.
