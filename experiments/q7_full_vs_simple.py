"""
Questions 7 and 8: compare simple and full self-attention, with or without position embeddings,
on IMDb, IMDb-synth and XOR.

"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))      # the repository root, so the imports below work

import argparse
import random
import statistics
import time

import torch
import torch.nn.functional as F

from data_trf import load_imdb, load_imdb_synth, load_xor
from models.attention_classifier import AttentionClassifier
from utilities.padding import perform_padding


def load_data(name):
    if name == 'imdb':
        return load_imdb(final=False)
    if name == 'synth':
        return load_imdb_synth()
    if name == 'xor':
        return load_xor()
    raise ValueError(f'Unknown dataset: {name}')


def batches(x, y, batch_size, pad_idx, max_len, shuffle):
    """Yield (inputs, targets) batches. The data is sorted by length, so we shuffle the order of the batches."""
    starts = list(range(0, len(x), batch_size))
    if shuffle:
        random.shuffle(starts)
    for i in starts:
        seqs = x[i:i + batch_size]
        target_length = min(max(len(s) for s in seqs), max_len)   # pad to the batch, but never beyond max_len
        inputs = perform_padding(seqs, target_length=target_length, pad_idx=pad_idx)
        targets = torch.tensor(y[i:i + batch_size], dtype=torch.long)
        yield inputs, targets


def evaluate(model, x, y, batch_size, pad_idx, max_len, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, targets in batches(x, y, batch_size, pad_idx, max_len, shuffle=False):
            inputs, targets = inputs.to(device), targets.to(device)
            correct += (model(inputs).argmax(dim=1) == targets).sum().item()
    model.train()
    return correct / len(x)


def train_once(args, data, seed, device):
    """Train one model from scratch and return (final, best) validation accuracy."""
    random.seed(seed)
    torch.manual_seed(seed)

    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = data
    pad_idx = w2i['.pad']

    model = AttentionClassifier(len(i2w), numcls, emb=args.emb, attention=args.attention, heads=args.heads,
                                pool=args.pool, pos=args.pos, max_len=args.max_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc, start = 0.0, time.time()
    for epoch in range(args.epochs):
        total_loss, num_batches = 0.0, 0
        for inputs, targets in batches(x_train, y_train, args.batch_size, pad_idx, args.max_len, shuffle=True):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs), targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        val_acc = evaluate(model, x_val, y_val, args.batch_size, pad_idx, args.max_len, device)
        best_acc = max(best_acc, val_acc)

        if (epoch + 1) % args.print_every == 0 or epoch + 1 == args.epochs:
            print(f'  seed {seed}  epoch {epoch + 1:3}/{args.epochs}   loss {total_loss / num_batches:.4f}   '
                  f'val. accuracy {val_acc:.4f}   time {time.time() - start:.0f}s')

    return val_acc, best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', dest='data', default='xor', choices=['imdb', 'synth', 'xor'])
    parser.add_argument('--attention', dest='attention', default='simple', choices=['simple', 'full'])
    parser.add_argument('--pool', dest='pool', default='select', choices=['mean', 'max', 'select'])
    parser.add_argument('--pos', dest='pos', action='store_true', help='Use position embeddings (question 8).')
    parser.add_argument('-l', '--learning-rate', dest='lr', default=1e-3, type=float)
    parser.add_argument('-b', '--batch-size', dest='batch_size', default=32, type=int)
    parser.add_argument('-e', '--epochs', dest='epochs', default=20, type=int)
    parser.add_argument('--emb', dest='emb', default=300, type=int)
    parser.add_argument('--heads', dest='heads', default=6, type=int)
    parser.add_argument('--max-len', dest='max_len', default=256, type=int)
    parser.add_argument('--runs', dest='runs', default=1, type=int, help='Repeat with different seeds.')
    parser.add_argument('--print-every', dest='print_every', default=1, type=int)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    data = load_data(args.data)

    finals, bests = [], []
    for run in range(args.runs):
        final_acc, best_acc = train_once(args, data, seed=run, device=device)
        finals.append(final_acc)
        bests.append(best_acc)

    mean_final = statistics.mean(finals)
    print(f'RESULT data={args.data} attention={args.attention} pool={args.pool} pos={args.pos} lr={args.lr} '
          f'batch_size={args.batch_size} epochs={args.epochs} runs={args.runs} | '
          f'final val_acc per run={[round(a, 4) for a in finals]} mean={mean_final:.4f} | '
          f'best val_acc per run={[round(a, 4) for a in bests]}')


if __name__ == '__main__':
    main()