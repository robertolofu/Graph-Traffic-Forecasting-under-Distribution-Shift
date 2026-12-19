"""Baseline temporale senza grafo: una GRU condivisa da tutti i sensori."""

import torch.nn as nn


class GRUTimeSeries(nn.Module):
    """GRU sulla storia di ogni sensore, presa da sola, senza scambio di informazione con
    gli altri sensori; testa lineare sull'ultimo stato."""

    def __init__(self, input_dim=4, hidden_dim=32, output_dim=3, n_quantiles=1):
        super().__init__()

        self.gru = nn.GRU(
            input_dim,  # Canali di ingresso per ogni passo (velocità, maschera e codifiche orarie)
            hidden_dim,  # Dimensione dello stato nascosto
            batch_first=True,  # Le sequenze arrivano come [batch, tempo, canali]
        )

        # Una uscita per orizzonte, moltiplicata per il numero di quantili
        self.n_quantiles = n_quantiles
        self.fc = nn.Linear(hidden_dim, output_dim * n_quantiles)  # Testa lineare: stato -> previsioni

    def forward(self, x):
        # x: [B, T, N, C], cioè batch, passi di storia, sensori, canali
        B, T, N, C = x.shape

        # I sensori finiscono nella dimensione di batch: ogni sensore è una sequenza a sé
        x = x.permute(0, 2, 1, 3)  # [B, N, T, C]
        x = x.reshape(B * N, T, C)  # [B*N, T, C]

        out, _ = self.gru(x)  # out: [B*N, T, H], lo stato finale non serve
        # Solo l'ultimo passo: tutti gli orizzonti si prevedono insieme (niente teacher forcing)
        out = out[:, -1, :]  # [B*N, H]
        out = self.fc(out)  # [B*N, orizzonti * quantili]

        # Di nuovo [B, N, orizzonti], oppure [B, N, orizzonti, quantili]
        out = out.reshape(B, N, -1)
        if self.n_quantiles > 1:
            out = out.reshape(B, N, -1, self.n_quantiles)  # Orizzonti separati dai quantili
        return out
