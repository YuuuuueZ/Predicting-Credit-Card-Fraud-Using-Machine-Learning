import torch
import torch.nn as nn


class AttnFirstLSTM(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        
        self.attn_score = nn.Linear(in_dim, 1)   # (B, L, 1)

        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )

        self.fc = nn.Linear(hidden, 64)
        self.bn = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(dropout)

        self.out = nn.Linear(64, 1)

    def forward(self, x, mask=None):
        """
        x: (B, L, F)
        mask: (B, L), optional (1=valid, 0=pad)
        """
        B, L, F = x.shape

        # --------------------
        # Step 1: Attention on input
        # --------------------
        scores = self.attn_score(x).squeeze(-1)   # (B, L)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)
        attn = torch.softmax(scores, dim=1)       # (B, L)

        # Weight the input features by attention
        x_weighted = x * attn.unsqueeze(-1)       # (B, L, F)

        # --------------------
        # Step 2: LSTM stack
        # --------------------
        h, (h_n, c_n) = self.lstm(x_weighted)     # h: (B, L, H), h_n: (num_layers, B, H)

        # Take the last hidden state from top LSTM layer
        last_hidden = h_n[-1]                     # (B, H)

        # --------------------
        # Step 3: Dense + BN + Dropout
        # --------------------
        z = self.fc(self.dropout(last_hidden))    # (B, 64)
        z = self.bn(z)
        z = torch.relu(z)

        # --------------------
        # Step 4: Output
        # --------------------
        logits = self.out(self.dropout(z)).squeeze(-1)  # (B,)
        
        return logits, attn
    