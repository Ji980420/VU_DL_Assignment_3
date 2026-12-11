import torch
from utilities.batching import sample_batch
import torch.distributions as dist
import torch.nn.functional as F

def sample(lnprobs, temperature=1.0): 

    """ Sample an element from a categorical distribution
        :param lnprobs: Outcome logits 
        :param temperature: Sampling temperature. 1.0 follows the given distribution, 0.0 returns the maximum probability element. 
        :return: The index of the sampled element. 
    """ 
    
    if temperature == 0.0: 
        return lnprobs.argmax()
    p = F.softmax(lnprobs / temperature, dim=0) 
    cd = dist.Categorical(p)

    return cd.sample()

# the function is given in the assignment.

def generate(model, seed, length=200, temperature=1.0, context=256):

    was_training = model.training
    model.eval()                                       # no dropout while sampling

    seq = seed.clone()
    for _ in range(length):
        x = seq[-context:][None, :]                    # (1, t), t <= context
        logits = model(x)[0, -1, :]                    # (vocab,), prediction for the next token
        nxt = sample(logits, temperature)
        seq = torch.cat([seq, nxt.view(1)])

    model.train(was_training)
    return seq


def sample_from_data(model, data, i2c, seed_len=16, length=200, temperature=1.0, context=256):
 
    seed = sample_batch(data, 1, seed_len)[0]
    out = generate(model, seed, length=length, temperature=temperature, context=context)
    to_str = lambda idx: ''.join(i2c[i] for i in idx.tolist())
    return to_str(out[:seed_len]), to_str(out[seed_len:])
