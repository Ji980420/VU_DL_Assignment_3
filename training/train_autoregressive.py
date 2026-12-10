import math
import torch
import torch.nn.functional as F

from utilities.batching import sample_batch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def estimate_val_bits(model, data, context=256, batch_size=16, num_batches=1000, device=DEVICE):

    was_training = model.training
    model.eval()                                            # no dropout during evaluation

    total, n = 0.0, 0
    for _ in range(num_batches):
        batch = sample_batch(data, batch_size, context + 1).to(device)
        x, target = batch[:, :-1], batch[:, -1]             # (b, context), (b,)

        logits = model(x)[:, -1, :]                         # (b, vocab), last position only
        nats = F.cross_entropy(logits, target, reduction='sum')   # sum of -ln p(t)
        total += nats.item()
        n += target.size(0)

    model.train(was_training)
    return total / n / math.log(2)                          # nats -> bits


def lr_at(step, lr, warmup, total_steps=None, min_lr_frac=0.1):
    # linear warmup from 0 to lr over `warmup` steps
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    # then constant (total_steps=None), or cosine decay to min_lr_frac * lr at total_steps
    if total_steps is None:
        return lr
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def train(model, data, steps, batch_size=32, context=256, lr=3e-4, warmup=500, clip=1.0,
          device=DEVICE, log_every=50, callback=None, callback_every=None, opt=None, start_step=0,
          total_steps=None, min_lr_frac=0.1):

    model.to(device).train()
    if opt is None:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    hist = {'step': [], 'loss': [], 'grad_norm': [], 'lr': []}

    for step in range(start_step, start_step + steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step, lr, warmup, total_steps, min_lr_frac)

        batch = sample_batch(data, batch_size, context + 1).to(device)
        x, y = batch[:, :-1], batch[:, 1:]                  # target = input shifted one to the left

        logits = model(x)                                   # (b, t, vocab)
        # cross_entropy wants the class dimension second: (b, vocab, t) vs target (b, t)
        loss = F.cross_entropy(logits.transpose(1, 2), y, reduction='sum') / y.numel()

        opt.zero_grad()
        loss.backward()
        # clip_grad_norm_ returns the total norm BEFORE clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float('inf'))
        opt.step()

        hist['step'].append(step)
        hist['loss'].append(loss.item())
        hist['grad_norm'].append(grad_norm.item())
        hist['lr'].append(opt.param_groups[0]['lr'])

        if log_every and (step + 1) % log_every == 0:
            print(f'step {step + 1:6d} | loss {loss.item():.3f} nats | grad norm {grad_norm.item():.2f} '
                  f'| lr {opt.param_groups[0]["lr"]:.2e}', flush=True)

        if callback is not None and callback_every and (step + 1) % callback_every == 0:
            callback(step + 1, model)

    return hist, opt
