# Session-Based & Sequential Recommendation with GRU4Rec in PyTorch

A clean, modular educational implementation of GRU4Rec in PyTorch, evaluated on the MovieLens 100K dataset.

Developed as part of foundational research in Sequential and Agentic Recommender Systems.

---

## Architecture Overview

GRU4Rec uses a Gated Recurrent Unit (GRU) to model sequences of user interactions and predict the next item:

- **Item Embedding:** Represents item IDs as dense vectors.
- **GRU Layer:** Captures temporal dependencies across user interactions.
- **Prediction Layer:** Computes ranking scores over the entire catalog for the next item.

---

## Project Structure

sasrec_project/
├── data/
│   └── ml-100k/
│       └── u.data
├── model.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md

---

## Experimental Setup & Results

- **Dataset:** MovieLens 100K
- **Evaluation:** Chronological leave-one-out split per user, evaluated over the full item catalog (1,682 items)
- **Training Setup:** 10 epochs on CPU

| Metric | Best Observed Score | Epoch |
| :--- | :--- | :--- |
| **Hit@10** | **0.0488** | Epoch 7 |
| **NDCG@10** | **0.0223** | Epoch 6 |

---

## Quickstart

### 1. Environment Setup

python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

### 2. Training and Evaluation

python train.py

---

## References

- Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016). *Session-based Recommendations with Recurrent Neural Networks*. ICLR.
- Hidasi, B., & Karatzoglou, A. (2018). *Recurrent Neural Networks with Top-k Gains for Session-based Recommendations*. CIKM. https://doi.org/10.1145/3269206.3271761

---

## Author

Reyhaneh Osouli
PhD Student in Software Engineering  
GitHub: https://github.com/osouli-reyhaneh
