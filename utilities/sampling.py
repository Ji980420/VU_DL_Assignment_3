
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