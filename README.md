# Explainable AI-Driven Hybrid Framework for Arabic Cyberbullying Detection on the X Platform

Official repository for the research paper **"Explainable AI-Driven Hybrid Framework for Arabic Cyberbullying Detection on the X Platform"** (Faculty of Computing and Information, Al-Baha University).

## Overview
This study proposes a multi-embedding fusion and Explainable AI (XAI) framework for detecting Arabic cyberbullying on the X platform. It combines contextual, subword, and latent semantic representations (**EF+LSA**):
- **AraBERTv2-Twitter** (768-dim `[CLS]` contextual embeddings)
- **FastText** (300-dim subword embeddings)
- **LSA** (256-dim Truncated SVD over character-level TF-IDF)
- **Weighted Early Fusion:** `0.8 * (AraBERT + FastText) + 0.2 * LSA`

Experiments are evaluated on the balanced **ArCyb** dataset (**4,140** manually labeled X posts: 2,070 bullying and 2,070 non-bullying) using an 80/20 stratified split and 5-fold cross-validation, followed by post-hoc interpretability via **LIME** and **SHAP**.

## Repository Structure
- `ML_Training_Experiments.ipynb` — Text preprocessing, hybrid feature fusion (`EF+LSA`), training and evaluation of ML classifiers (MLP, SVM, CatBoost, RF, LR), ROC/AUC analysis, and LIME/SHAP explainability experiments.
- `compare_embeddings.ipynb` — Comparative experiments across single, pairwise, and fused embedding representations (`FastText`, `AraBERT`, `LSA`, `AraBERT + FastText`, `AraBERT + LSA`, `FastText + LSA`, and `EF+LSA`).
- `README.md` — Project documentation.

## Key Results (EF+LSA Representation)
| Classifier | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **MLP** (Best) | **94.81%** | **94.84%** | **94.81%** | **94.81%** |
| **SVM** | 94.44% | 94.47% | 94.44% | 94.44% |
| **CatBoost** | 93.84% | 93.84% | 93.84% | 93.84% |
| **RF** | 92.15% | 92.15% | 92.15% | 92.15% |
| **LR** | 91.67% | 91.67% | 91.67% | 91.67% |

- **MLP ROC-AUC:** `0.983` on the held-out test set.

## How to Run
1. Open the notebooks in **Google Colab** (recommended, as experiments were conducted on Google Colab Pro with Python) or download the `.ipynb` files for Jupyter.
2. Ensure the dataset paths and required NLP/ML libraries (`transformers`, `scikit-learn`, `catboost`, `lime`, `shap`, `fasttext`) are configured before running cells.

## Authors
- Khawla H. Alomari
- Noura M. Alghamdi
- Raghad S. Alghamdi
- Sumaya H. Alsuhaimi
- Yara S. Alghamdi
- Abdulkareem Alzahrani *(Corresponding Author / Supervisor)*

**Affiliation:** Faculty of Computing and Information, Al-Baha University, Al-Baha 65779, Saudi Arabia.

## Funding & Acknowledgments
This article is derived from a research grant funded by the Research, Development, and Innovation Authority (RDIA) — Kingdom of Saudi Arabia — Grant No. `12803-BAHA-2023-BU-R-3-1-EI-`.

## Citation
```bibtex
@article{alomari2026explainable,
  title   = {Explainable AI-Driven Hybrid Framework for Arabic Cyberbullying Detection on the X Platform},
  author  = {Alomari, Khawla H. and Alghamdi, Noura M. and Alghamdi, Raghad S. and Alsuhaimi, Sumaya H. and Alghamdi, Yara S. and Alzahrani, Abdulkareem},
  journal = {Journal Not Specified},
  year    = {2026}
}