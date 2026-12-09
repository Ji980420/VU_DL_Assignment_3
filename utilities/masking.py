import torch


def mask_causal_(matrices, maskval=float('-inf')):

    h, w = matrices.size(-2), matrices.size(-1)
    i, j = torch.triu_indices(h, w, offset=1, device=matrices.device)   # offset=1 keeps the diagonal
    matrices[..., i, j] = maskval
    return matrices
