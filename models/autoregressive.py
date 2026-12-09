import torch
import torch.nn as nn

from models.transformer_block import TransformerBlock


class AutoregressiveTransformer(nn.Module):

    def __init__(self, vocab, emb=300, heads=6, depth=6, context=256, dropout=0.1):
        super().__init__()
        self.context = context

        self.token_emb = nn.Embedding(vocab, emb)
        self.pos_emb   = nn.Embedding(context, emb)

        self.blocks = nn.Sequential(*[
            TransformerBlock(emb, heads=heads, dropout=dropout, causal=True) for _ in range(depth)
        ])

        self.toprobs = nn.Linear(emb, vocab)

    def forward(self, x):
        b, t = x.size()
        assert t <= self.context, f'sequence length {t} exceeds context {self.context}'

        tokens = self.token_emb(x)                                   # (b, t, e)
        positions = self.pos_emb(torch.arange(t, device=x.device))   # (t, e)
        x = tokens + positions[None, :, :]                           # (b, t, e), broadcast over batch

        x = self.blocks(x)                                           # (b, t, e)
        return self.toprobs(x)                                       # (b, t, vocab) logits
