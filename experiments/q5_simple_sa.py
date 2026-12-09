
import sys
from sympy import evaluate
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(str(Path(__file__).parent.parent))

from utilities.padding import perform_padding
from data_trf import load_imdb, load_imdb_synth, load_toy, load_wp, load_xor
from models.simple_attention import simpleSelfAttention

def evaluate(model, x_val, y_val, pad_idx, max_length, device, batch_size):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for i in range(0, len(x_val), batch_size):
            batch_sequences = x_val[i:i + batch_size]
            batch_labels = y_val[i:i + batch_size]

            sequences_with_padding = perform_padding(batch_sequences, target_length=max_length, pad_idx=pad_idx).to(device)
            labels_to_tensor = torch.tensor(batch_labels, dtype=torch.long).to(device)

            outputs = model(sequences_with_padding)
            _, predicted = torch.max(outputs.data, 1)

            total += labels_to_tensor.size(0)
            correct += (predicted == labels_to_tensor).sum().item()

    return correct / total

def train_model(model, optimizer, x_train, y_train, x_val, y_val, pad_idx, max_length, device, batch_size, epochs=5):
    print('\n## Starting training')
    for epoch in range(epochs):
        print(f'epoch {epoch:03}')
        model.train()
        total_loss = 0.0

        correct = 0
        total = 0

        for i in range(0, len(x_train), batch_size):
            batch_sequences = x_train[i:i + batch_size]
            batch_labels = y_train[i:i + batch_size]

            sequences_with_padding = perform_padding(batch_sequences, target_length=max_length, pad_idx=pad_idx).to(device)
            labels_to_tensor = torch.tensor(batch_labels, dtype=torch.long).to(device)

            optimizer.zero_grad()
            outputs = model(sequences_with_padding)
            loss = F.cross_entropy(outputs, labels_to_tensor)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels_to_tensor).sum().item()
            total += labels_to_tensor.size(0)

        avg_loss = total_loss / len(x_train)
        val_accuracy = evaluate(model, x_val, y_val, pad_idx, max_length, device, batch_size)

        print(f'   running loss: {avg_loss:.4}')
        print(f'   training accuracy: {correct / total:.4}')
        print(f'   validation accuracy: {val_accuracy:.4}')

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb_synth()
    #(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_xor()
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    
    pad_idx = w2i[".pad"]
    size = len(i2w)

    model = simpleSelfAttention(amount_of_tokens=size, embedding_size=300, nr_classes=numcls).to(device)
    #model = simpleSelfAttention(amount_of_tokens=size, embedding_size=300, nr_classes=numcls, pool='max').to(device)
    #model = simpleSelfAttention(amount_of_tokens=size, embedding_size=300, nr_classes=numcls, pool='select').to(device)

    batch_size = 256
    max_length = 256
    epochs = 5
    learning_rate = 0.03
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_model(model, optimizer, x_train, y_train, x_val, y_val, pad_idx, max_length, device, batch_size, epochs)
        
if __name__ == '__main__':
    main()