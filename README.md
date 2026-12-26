# Session-Based & Sequential Recommendation with GRU4Rec in PyTorch

A clean, modular, and reproducible implementation of **GRU4Rec** (*Session-based Recommendations with Recurrent Neural Networks*), evaluated on the benchmark MovieLens 100K dataset.

Developed as part of foundational research in **Sequential & Agentic Recommender Systems (RecSys)** and **Explainable Recommender Systems (XRS)**.

---

## Architecture Overview

Traditional collaborative filtering models (like Matrix Factorization or NCF) assume static user preferences across time. In contrast, **GRU4Rec** models user interactions as dynamic temporal sequences:

1. **Item Embedding Layer**: Projects discrete item IDs into dense continuous representations.
2. **Gated Recurrent Unit (GRU)**: Captures temporal dependencies and evolving user taste across interaction sessions.
3. **Sequential Prediction Head**: Computes recommendation scores over the entire item catalog for the next prospective interaction.

---

## Project Structure

\\\	ext
gru4rec_project/
|
|-- data/
|   \-- ml-100k/
|       \-- u.data            # Chronologically ordered interactions
|-- model.py                  # PyTorch GRU4Rec model definition
|-- train.py                  # Temporal pipeline, training loop, and evaluation
|-- requirements.txt          # Python dependencies
|-- .gitignore                # Ignored environments, cache, and datasets
\-- README.md                 # Project documentation
\\\

---

## Experimental Setup & Results

- **Dataset**: MovieLens 100K (100,000 interactions across 1,682 items)
- **Sequence Splitting**: Leave-One-Out chronological split per user
- **Candidate Evaluation**: Full catalog (ranking target item against all 1,682 items)
- **Optimizer**: Adam (lr = 0.001)
- **Loss Function**: Cross-Entropy Loss (Next-Item Prediction)

| Metric | Value (Top-10) |
| :--- | :--- |
| **Hit@10** | **0.0488** (4.88%) |
| **NDCG@10** | **0.0223** |

*Note: Evaluation is strictly full-catalog across all items, ensuring rigorous ranking performance.*

---

## Quickstart

### 1. Clone Repository & Setup Virtual Environment
\\\ash
git clone https://github.com/osouli-reyhaneh/gru4rec-pytorch.git
cd gru4rec-pytorch
python -m venv venv
\\\

Activate the environment:
- **Windows (PowerShell)**: \.\venv\Scripts\Activate.ps1\
- **Linux/macOS**: \source venv/bin/activate\

### 2. Install Dependencies
\\\ash
pip install -r requirements.txt
\\\

### 3. Run Training & Evaluation
\\\ash
python train.py
\\\

---

## References

- Hidasi, B., & Karatzoglou, A. (2018). *Recurrent Neural Networks with Top-k Gains for Session-based Recommendations*. CIKM. [DOI: 10.1145/3269206.3271761](https://dl.acm.org/doi/abs/10.1145/3269206.3271761)
- Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016). *Session-based Recommendations with Recurrent Neural Networks*. ICLR.

---

## Author

**Reyhaneh Osoli**  
PhD Student in Software Engineering  
[GitHub Profile](https://github.com/osouli-reyhaneh)
