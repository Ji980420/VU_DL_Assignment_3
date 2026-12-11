import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utilities.masking import mask_causal_


class SelfAttention(nn.Module):
    """
    Multi-head self-attention with scaling and separate key/query/value projections.
    Input and output: (batch, time, emb)
    """

    def __init__(self, emb, heads=6, causal=False):
        super().__init__()
        assert emb % heads == 0, f'emb ({emb}) must be divisible by heads ({heads})'

        self.emb, self.heads = emb, heads
        self.causal = causal                    # True: position i may only attend to positions j <= i

        self.tokeys    = nn.Linear(emb, emb, bias=False)
        self.toqueries = nn.Linear(emb, emb, bias=False)
        self.tovalues  = nn.Linear(emb, emb, bias=False)
        self.unifyheads = nn.Linear(emb, emb)   # the final linear operation

    def forward(self, x):
        b, t, e = x.size()
        h = self.heads
        s = e // h                              # embedding size per head

        # (b, t, e) -> (b, t, h, s) -> (b, h, t, s)
        keys    = self.tokeys(x).view(b, t, h, s).transpose(1, 2)
        queries = self.toqueries(x).view(b, t, h, s).transpose(1, 2)
        values  = self.tovalues(x).view(b, t, h, s).transpose(1, 2)

        # (b, h, t, s) @ (b, h, s, t) -> (b, h, t, t)
        weights = queries @ keys.transpose(-2, -1) / math.sqrt(s)
        assert weights.size() == (b, h, t, t)

        if self.causal:
            mask_causal_(weights)               # -inf above the diagonal, 0 after the softmax

        weights = F.softmax(weights, dim=-1)    # each row sums to 1 over the keys

        # (b, h, t, t) @ (b, h, t, s) -> (b, h, t, s)
        out = weights @ values
        assert out.size() == (b, h, t, s)

        # (b, h, t, s) -> (b, t, h, s) -> (b, t, e)
        out = out.transpose(1, 2).reshape(b, t, e)

        return self.unifyheads(out)


"""
    torch.manual_seed(0)
x = torch.randn(4, 10, 300)

# 1. Shapes
att = SelfAttention(300, heads=6)
y = att(x)
print(y.shape)                     # torch.Size([4, 10, 300])

# 2. With 1 head and identity projections, it must equal (scaled) simple self-attention
att1 = SelfAttention(300, heads=1)
with torch.no_grad():
    for lin in [att1.tokeys, att1.toqueries, att1.tovalues, att1.unifyheads]:
        lin.weight.copy_(torch.eye(300))
        if lin.bias is not None:
            lin.bias.zero_()

w = F.softmax(x @ x.transpose(1, 2) / math.sqrt(300), dim=-1)
expected = w @ x
print(torch.allclose(att1(x), expected, atol=1e-5))   # True

"""
