import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import GRU4Rec

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

MAX_SEQ_LEN = 10
BATCH_SIZE = 128
EMBEDDING_DIM = 64
HIDDEN_DIM = 128
EPOCHS = 10
LR = 0.001
DEVICE = torch.device("cpu")


def load_and_preprocess_data(data_path="data/ml-100k/u.data"):
    columns = ["user_id", "item_id", "rating", "timestamp"]
    df = pd.read_csv(data_path, sep="\t", names=columns)

    # Sort interactions chronologically
    df = df.sort_values(by=["user_id", "timestamp"])

    # Remap items to 1-based indexing (0 is reserved for padding)
    unique_items = df["item_id"].unique()
    item_map = {item: idx + 1 for idx, item in enumerate(unique_items)}
    df["item_idx"] = df["item_id"].map(item_map)
    num_items = len(unique_items)

    user_sequences = df.groupby("user_id")["item_idx"].apply(list).to_dict()

    train_data = []
    test_data = []

    for user, seq in user_sequences.items():
        if len(seq) < 3:
            continue
        # Split: everything except last is train, last interaction is test target
        train_seq = seq[:-1]
        target_train = train_seq[-1]
        input_train = train_seq[:-1]
        train_data.append((input_train, target_train))

        test_seq = seq[:-1]
        target_test = seq[-1]
        test_data.append((test_seq, target_test))

    return train_data, test_data, num_items


class SeqDataset(Dataset):
    def __init__(self, data, max_len=MAX_SEQ_LEN):
        self.data = data
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq, target = self.data[idx]
        # Pad or truncate sequence to fixed length
        if len(seq) < self.max_len:
            padded_seq = [0] * (self.max_len - len(seq)) + seq
        else:
            padded_seq = seq[-self.max_len:]
        return torch.tensor(padded_seq, dtype=torch.long), torch.tensor(target, dtype=torch.long)


def evaluate(model, test_loader, num_items, k=10):
    model.eval()
    hits, ndcgs = [], []

    with torch.no_grad():
        for seqs, targets in test_loader:
            seqs, targets = seqs.to(DEVICE), targets.to(DEVICE)
            logits = model(seqs)

            # Get top-k recommended items
            _, top_k = torch.topk(logits, k, dim=-1)

            for target, recs in zip(targets, top_k):
                target_val = target.item()
                recs_list = recs.tolist()

                if target_val in recs_list:
                    hits.append(1.0)
                    rank = recs_list.index(target_val)
                    ndcgs.append(1.0 / np.log2(rank + 2))
                else:
                    hits.append(0.0)
                    ndcgs.append(0.0)

    return np.mean(hits), np.mean(ndcgs)


def main():
    print("Loading MovieLens 100K data for GRU4Rec...")
    train_data, test_data, num_items = load_and_preprocess_data()
    print(f"Total Items: {num_items} | Train Sessions: {len(train_data)} | Test Sessions: {len(test_data)}")

    train_loader = DataLoader(SeqDataset(train_data), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(SeqDataset(test_data), batch_size=BATCH_SIZE, shuffle=False)

    model = GRU4Rec(num_items=num_items, embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("\nStarting Training on CPU...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for seqs, targets in train_loader:
            seqs, targets = seqs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            logits = model(seqs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        hit_10, ndcg_10 = evaluate(model, test_loader, num_items, k=10)
        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] - Loss: {avg_loss:.4f} | Hit@10: {hit_10:.4f} | NDCG@10: {ndcg_10:.4f}")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
