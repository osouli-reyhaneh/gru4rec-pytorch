# Session-Based & Sequential Recommendation with GRU4Rec in PyTorch

A clean, modular, and reproducible implementation of **GRU4Rec** (Session-based Recommendations with Recurrent Neural Networks), evaluated on the benchmark **MovieLens 100K** dataset.

Developed as part of foundational research in Sequential & Agentic Recommender Systems (RecSys) and Explainable Recommender Systems (XRS).

---

## Architecture Overview

Traditional collaborative filtering models (like Matrix Factorization or NCF) assume static user preferences across time. In contrast, **GRU4Rec** models user interactions as dynamic temporal sequences:

1. **Item Embedding Layer:** Projects discrete item IDs into dense continuous representations.
2. **Gated Recurrent Unit (GRU):** Captures temporal dependencies and evolving user taste across interaction sessions.
3. **Sequential Prediction Head:** Computes recommendation scores over the entire item catalog for the next prospective interaction.

---

## Project Structure
```text
gru4rec_project/
│
├── data/
│   └── ml-100k/
│       └── u.data            # Chronologically ordered interactions
├── model.py                  # PyTorch GRU4Rec model definition
├── train.py                  # Temporal pipeline, training loop, and evaluation
├── requirements.txt          # Python dependencies
├── .gitignore                # Ignored environments, cache, and datasets
└── README.md                 # Project documentation
