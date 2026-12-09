import torch


def sample_batch(data, b, l):

    N = data.size(0)
    starts = torch.randint(0, N - l + 1, (b,))           # (b,)   random start positions
    idx = starts[:, None] + torch.arange(l)[None, :]      # (b, l) indices via broadcasting
    return data[idx].long()                               # (b, l) one gather, cast for nn.Embedding
