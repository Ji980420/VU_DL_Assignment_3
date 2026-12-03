import sys, torch
import torch.nn as nn
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from data_trf import load_imdb, load_imdb_synth, load_toy, load_wp, load_xor

class baselineModel(nn.Module):

    def __init__(self, amount_of_tokens: int, embedding_size: int = 300, nr_classes: int = 2, pool: str = 'mean'):
        super().__init__()

        self.embeddingLayer = nn.Embedding(num_embeddings = amount_of_tokens, embedding_dim = embedding_size)   #length of i2w is the amount_of_tokens
        self.poolingLayer = pool
        self.linearLayer = nn.Linear(embedding_size, nr_classes)

    def forward(self, input):
        input = self.embeddingLayer(input)

        match self.poolingLayer:
            case 'mean':
                input = input.mean(dim=1)
            case 'max':
                input = input.max(dim=1).values
            case 'select':
                input = input[:, 0, :]
            case _:
                raise ValueError("Unknown command for pooling!")

        output = self.linearLayer(input)
        
        return output
