"""Modello principale: blocchi graph-temporal (GCN o GAT, poi GRU) e testa a quantili.

    x [B, T, N, C] -> [GCN -> GCN -> GRU] x 2 -> ultimo passo -> fc -> [B, N, 3, Q]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)  # W, applicato ai vicini
        # B: niente bias, basta quello di self.linear
        self.linear_self = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, adj):
        # x: [B*T, N, C], adj: [B*T, N, N]
        # Anche il bias di self.linear passa per A_norm: dove le righe sommano a 1 resta
        # uguale, nel grafo identity si annulla
        h_self = self.linear_self(x)  # X B: contributo del nodo stesso
        x = self.linear(x)  # X W
        x = torch.bmm(adj, x)  # A_norm (X W): media pesata dei vicini, per ogni grafo del batch
        return x + h_self


class GATLayer(nn.Module):
    """Attenzione a una testa (scaled dot-product), ristretta ai vicini dal grafo."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.d_k = out_features  # Dimensione di query e key, usata per scalare i punteggi
        self.w_q = nn.Linear(in_features, out_features)  # Proiezione delle query
        self.w_k = nn.Linear(in_features, out_features)  # Proiezione delle key
        self.w_v = nn.Linear(in_features, out_features)  # Proiezione dei value
        self.linear_self = nn.Linear(in_features, out_features, bias=False)  # Termine del nodo stesso

    def forward(self, x, mask):
        query = self.w_q(x)  # [B*T, N, H]
        key = self.w_k(x)
        value = self.w_v(x)

        # mask: True dove il nodo di riga può guardare quello di colonna (diagonale compresa)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.d_k)  # Punteggi [B*T, N, N]
        attention_scores = attention_scores.masked_fill(mask == 0, -1e9)  # I non vicini prendono peso ~0 dopo la softmax
        attention_scores = attention_scores.softmax(dim=-1)  # Ogni riga somma a 1
        return attention_scores @ value + self.linear_self(x)  # Media pesata dei vicini più il nodo stesso


def make_graph_layers(Layer, input_dim, hidden_dim, num_layers):
    """Lista di num_layers layer: il primo porta input_dim a hidden_dim, gli altri restano a hidden_dim."""
    layers = nn.ModuleList()  # ModuleList, così i parametri dei layer vengono registrati nel modello
    layers.append(Layer(input_dim, hidden_dim))
    for _ in range(num_layers - 2):
        layers.append(Layer(hidden_dim, hidden_dim))  # Eventuali layer intermedi
    if num_layers > 1:
        layers.append(Layer(hidden_dim, hidden_dim))  # Ultimo layer
    return layers


class GraphTemporalForecaster(nn.Module):
    """Due blocchi spazio-tempo uguali, poi funzione lineare sull'ultimo istante."""

    def __init__(self, input_dim=4, hidden_dim=32, output_dim=3, num_layers=2, dropout=0.5, n_quantiles=1, layer="gcn"):
        super().__init__()
        self.dropout = dropout

        Layer = GATLayer if layer == "gat" else GCNLayer  # GCN per il modello principale, GAT per la variante
        # Primo blocco: layer di grafo, poi GRU
        self.gcn_layers = make_graph_layers(Layer, input_dim, hidden_dim, num_layers)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        # Secondo blocco
        self.gcn_layers_2 = make_graph_layers(Layer, hidden_dim, hidden_dim, num_layers)
        self.gru_2 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.n_quantiles = n_quantiles
        self.fc = nn.Linear(hidden_dim, output_dim * n_quantiles)  # Una uscita per orizzonte e quantile

    def spatial(self, x, adj, gcn_layers):
        """Parte spaziale, istante per istante. x [B, T, N, C] -> [B, T, N, H].

        Ogni istante di ogni finestra è un grafo a sé: si piegano B e T nella dimensione di batch
        e si usa la stessa adiacenza per tutti.
        """
        B, T, N, C = x.shape
        x = x.reshape(B * T, N, C)  # [B*T, N, C]
        adj = adj.expand(B * T, N, N)  # Stesso grafo per ogni istante: [N, N] -> [B*T, N, N]
        for i, gcn_layer in enumerate(gcn_layers):
            x = gcn_layer(x, adj)
            # ReLU e dropout solo fra un layer e l'altro
            if i < len(gcn_layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x.reshape(B, T, N, -1)  # Di nuovo finestre e istanti separati

    def temporal(self, x, gru):
        """Parte temporale, sensore per sensore: come nella baseline, i sensori vanno nel batch."""
        B, T, N, H = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, N, T, H]
        x = x.reshape(B * N, T, H)  # Ogni sensore diventa una sequenza
        out, _ = gru(x)  # [B*N, T, H]: si tiene l'uscita a ogni passo per il blocco successivo
        out = out.reshape(B, N, T, -1)
        return out.permute(0, 2, 1, 3)  # Di nuovo [B, T, N, H]

    def forward(self, x, adj):
        # x: [B, T, N, C], adj: [N, N] (pesi normalizzati per il GCN, maschera booleana per la GAT)
        B, T, N, C = x.shape
        x = self.temporal(self.spatial(x, adj, self.gcn_layers), self.gru)  # Primo blocco
        x = self.temporal(self.spatial(x, adj, self.gcn_layers_2), self.gru_2)  # Secondo blocco

        # Ultimo istante -> [B, N, orizzonti * quantili]
        out = x[:, -1]  # [B, N, H]
        out = self.fc(out)
        if self.n_quantiles > 1:
            out = out.reshape(B, N, -1, self.n_quantiles)  # [B, N, orizzonti, quantili]
        return out
