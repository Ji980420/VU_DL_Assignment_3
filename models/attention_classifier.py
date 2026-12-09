"""
Questions 7 and 8: a classifier with one self-attention layer, where the type of attention (simple or full),
the pooling and the position embeddings can be chosen.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.multihead_attention import SelfAttention


class SimpleSelfAttention(nn.Module):
    """
    Simple self-attention: no parameters, no scaling, one head, and the input vectors are used as
    keys, queries and values.
    Input and output: (batch, time, emb)
    """

    def forward(self, x):
        weights = F.softmax(x @ x.transpose(1, 2), dim=-1)    # (b, t, t)
        return weights @ x                                    # (b, t, e)


class AttentionClassifier(nn.Module):
    """
    embedding (+ optional position embedding) -> one self-attention layer -> global pool -> linear
    """

    def __init__(self, vocab_size, numcls, emb=300, attention='simple', heads=6, pool='select',
                 pos=False, max_len=256):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, emb)
        self.pos_emb = nn.Embedding(max_len, emb) if pos else None

        if attention == 'simple':
            self.attention = SimpleSelfAttention()
        elif attention == 'full':
            self.attention = SelfAttention(emb, heads=heads)
        else:
            raise ValueError(f'Unknown attention type: {attention}')

        self.pool = pool
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):
        # x: (b, t) integer indices
        b, t = x.size()

        h = self.token_emb(x)                                 # (b, t, e)

        if self.pos_emb is not None:
            positions = torch.arange(t, device=x.device)      # (t,)
            h = h + self.pos_emb(positions)[None, :, :]       # (1, t, e), broadcast over the batch

        h = self.attention(h)                                 # (b, t, e)

        if self.pool == 'mean':
            h = h.mean(dim=1)
        elif self.pool == 'max':
            h = h.max(dim=1).values
        elif self.pool == 'select':
            h = h[:, 0, :]
        else:
            raise ValueError(f'Unknown pool: {self.pool}')    # h: (b, e)

        return self.linear(h)                                 # (b, numcls)
