"""LSTM-based music generation model (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MusicLSTM(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        lstm_units: int = 512,
        dense_units: int = 256,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        mult = 2 if bidirectional else 1

        self.lstm1 = nn.LSTM(1, lstm_units, batch_first=True, bidirectional=bidirectional)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(lstm_units * mult, lstm_units, batch_first=True, bidirectional=bidirectional)
        self.drop2 = nn.Dropout(dropout)
        self.lstm3 = nn.LSTM(lstm_units * mult, lstm_units, batch_first=True, bidirectional=bidirectional)
        self.drop3 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_units * mult, dense_units)
        self.drop4 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dense_units, n_vocab)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out)
        out, _ = self.lstm3(out)
        out = out[:, -1, :]
        out = self.drop3(out)
        out = torch.relu(self.fc1(out))
        out = self.drop4(out)
        return self.fc2(out)


def create_network(
    input_shape: tuple[int, int],
    n_vocab: int,
    lstm_units: int = 512,
    dense_units: int = 256,
    dropout: float = 0.3,
    bidirectional: bool = False,
) -> MusicLSTM:
    return MusicLSTM(
        n_vocab=n_vocab,
        lstm_units=lstm_units,
        dense_units=dense_units,
        dropout=dropout,
        bidirectional=bidirectional,
    )
