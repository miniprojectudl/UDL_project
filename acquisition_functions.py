import random
import torch

def random_func(config, pool_dataset):
    new_ids = random.sample(range(0, len(pool_dataset)), config.num_added_points)
    return new_ids


def max_entropy(config, probs, scores=None):
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
    if scores is not None:
        entropy = entropy * scores.to(entropy.device) * config.outlier_fine_weight
    _, new_ids = torch.topk(entropy, config.num_added_points)
    new_ids = new_ids.tolist()
    return new_ids

def bald(config, outputs, scores=None):
    probs = outputs.mean(0)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
    E_entropy  = -torch.sum(outputs * torch.log(outputs + 1e-10), dim=2).mean(0)
    bald = entropy - E_entropy
    if scores is not None:
        bald = bald * scores.to(bald.device) * config.outlier_fine_weight
    _, new_ids = torch.topk(bald, config.num_added_points)
    new_ids = new_ids.tolist()
    return new_ids

def variation_ratio(config, outputs):
    _, preds = outputs.max(-1)
    _, counts = torch.mode(preds, dim=0)
    var_ratio = 1 - counts.float() / config.num_mc_runs
    _, new_ids = torch.topk(var_ratio, config.num_added_points)
    new_ids = new_ids.tolist()
    return new_ids

def mean_std(config, outputs):
    Ex = outputs.mean(0)
    E_of_sq = (outputs ** 2).mean(0)
    sigma_c = torch.sqrt(torch.abs(E_of_sq - Ex ** 2))
    sigma = sigma_c.mean(-1)
    # print(sigma.shape)
    t, new_ids = torch.topk(sigma, config.num_added_points)
    # print(t)
    new_ids = new_ids.tolist()
    return new_ids