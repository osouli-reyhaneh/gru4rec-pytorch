import torch
import torch.nn as nn


class GRU4Rec(nn.Module):
    def __init__(self, num_items, embedding_dim=64, hidden_dim=128, num_layers=1, dropout=0.1):
        super(GRU4Rec, self).__init__()
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        # Index 0 is reserved for padding
        self.item_embeddings = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, num_items + 1)

    def forward(self, input_seq):
        # input_seq shape: (batch_size, seq_len)
        embedded = self.dropout(self.item_embeddings(input_seq))
        gru_out, _ = self.gru(embedded)
        # Take the output of the last interaction in the sequence
        last_hidden = gru_out[:, -1, :]
        logits = self.fc(last_hidden)
        return logits
