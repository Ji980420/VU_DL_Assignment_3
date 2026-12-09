import sys, torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from data_trf import load_imdb, load_imdb_synth, load_toy, load_wp, load_xor
from utilities.padding import perform_padding

class simpleSelfAttention(nn.Module):

    def __init__(self, amount_of_tokens: int, embedding_size: int = 300, nr_classes: int = 2):
        super().__init__()

        self.embeddingLayer = nn.Embedding(num_embeddings = amount_of_tokens, embedding_dim = embedding_size)   #length of i2w is the amount_of_tokens
        self.linearLayer = nn.Linear(embedding_size, nr_classes)

    def forward(self, input):
        b, t = input.size()
        e = self.embeddingLayer.embedding_dim

        #(b, t) -> (b, t, e)
        input = self.embeddingLayer(input) 
        assert input.size() == (b, t, e)

        key = input
        query = input
        value = input
        
        #(b, t, e) @ (b, e, t) = (b, t, t)
        attention_scores = torch.matmul(query, key.transpose(1, 2)) 
        
        #(b, t, t)
        weights = F.softmax(attention_scores, dim=-1) 
        assert weights.size() == (b, t, t)

        #(b, t, t) @ (b, t, e) = (b, t, e)
        output = torch.matmul(weights, value) 
        assert output.size() == (b, t, e)

        #(b, e)
        output = output.max(dim=1).values #(batch, emd)
        assert output.size() == (b, e)

        #(b, nr_classes)
        output = self.linearLayer(output) 
        assert output.size() == (b, self.linearLayer.out_features)
        
        return output
