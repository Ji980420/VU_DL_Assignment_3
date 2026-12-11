from models.multihead_attention import SelfAttention
import torch.nn as nn
import torch
class TransformerBlock(nn.Module):
    """
    One transformer block: self-attention and a feedforward layer, each followed by a
    residual connection, layer normalization and dropout.
    Input and output: (batch, time, emb)
    """

    def __init__(self, emb, heads=6, ff_mult=4, dropout=0.1, causal=False):
        super().__init__()

        self.attention = SelfAttention(emb, heads=heads, causal=causal)

        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)

        self.ff = nn.Sequential(
            nn.Linear(emb, ff_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_mult * emb, emb)
        )

        self.do = nn.Dropout(dropout)

    def forward(self, x):
        # x: (b, t, e)
        attended = self.attention(x)          # (b, t, e)
        x = self.norm1(attended + x)          # residual connection + layer norm
        x = self.do(x)

        fedforward = self.ff(x)               # (b, t, e), applied to each time step separately
        x = self.norm2(fedforward + x)        # residual connection + layer norm
        x = self.do(x)

        return x                              # (b, t, e)

