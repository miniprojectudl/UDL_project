import torch
from torchvision.datasets import MNIST
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import Dataset
import pickle


class NoisyMNIST(Dataset):
    def __init__(self, data_tensor, targets_tensor, noisy_mask=None):
        self.data = data_tensor 
        self.targets = targets_tensor
        self.noisy_mask = noisy_mask
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]
    
    def get_noisy_mask(self):
        return self.noisy_mask



def create_noisy_mnist(alpha, noise_rate):

    transform = transforms.ToTensor()


    train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
    x, y = train_dataset.data.float()/255, train_dataset.targets

    n_noisy = int(noise_rate * len(x))
    noisy_idx = np.random.choice(len(x), n_noisy, False)

    for i in noisy_idx:
        j = np.random.choice(len(x))
        x[i] = alpha*x[i] + (1-alpha)*x[j]

    return x, y, noisy_idx

def save_noisy_mnist(alpha=0.6, noise=0.4, filename='data/mixed_mnist.pkl'):
    x_noisy, y_noisy, noisy_idx = create_noisy_mnist(alpha=alpha, noise_rate=noise)
    
    x_tensor = torch.FloatTensor(x_noisy)
    y_tensor = torch.LongTensor(y_noisy)
    noisy_mask = torch.BoolTensor(np.isin(np.arange(len(x_noisy)), noisy_idx))
    
    dataset = NoisyMNIST(x_tensor, y_tensor, noisy_mask)

    torch.save({
        'dataset': dataset,
        'params': {'alpha': alpha, 'noise_rate': noise}
    }, filename)

def load_noisy_mnist(filename='data/mixed_mnist.pkl'):
    data_dict = torch.load(filename, weights_only=False)
    dataset = data_dict['dataset']
    return dataset
