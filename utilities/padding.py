import sys, torch
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from data_trf import load_imdb, load_imdb_synth, load_toy, load_wp, load_xor

def perform_padding(batch_sequences: list[list[int]], target_length: int = None, pad_idx: int = None) -> torch.Tensor:
    if target_length is None:
        target_length = max(len(seq) for seq in batch_sequences)

    padded_sequences = []
    for seq in batch_sequences:
        seq = seq[:target_length]
        padding = [pad_idx] * (target_length - len(seq))
        padded_sequences.append(seq + padding)

    return torch.tensor(padded_sequences, dtype=torch.long)

#the pad_idx for padding is  -->  pad_idx = w2i['.pad']
