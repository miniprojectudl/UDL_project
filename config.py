import os
import json
import torch
from dataclasses import dataclass, asdict, field
from typing import List
import numpy as np


@dataclass
class ExperimentConfig:
    experiment_id: str = "default_experiment"
    description: str = ""
    
    # data paths
    data_path: str = "./data"
    save_dir: str = "./experiments/"
    num_classes: int = 10
    
    # hyperparameters
    deterministic_test: bool = False  # if True, use deterministic output during testing (no MC dropout)
    acq_batch_size: int = 64
    train_batch_size: int = 8
    lr: float = 0.001
    epochs: int = 100
    early_stop: bool = False
    patience: int = 100  # for early stopping
    epsilon: float = 0.001  # for early stopping
    weight_decay: List[float] = field(default_factory=list)  # to be set after hyperparameter tuning
    weight_decay_update_freq: int = 10  # update every n acquisition steps

    # experiment params
    start_dataset_size : int = 20
    acq_steps: int = 100
    num_added_points: int = 10
    num_mc_runs: int = 50
    num_main_runs: int = 3
    acq_func: str = "random"  # options: 'random', 'max_entropy', 'bald', 'variation_ratio', 'mean_std', 'analytic_uncertainty', 'MFVI'
    retrain_between_acquisitions: bool = True

    # inference params
    inference_type: str = "MFVI" # "analytic"
    #for analytic
    sigma_c = torch.eye(10) # matrix (num_classes * num_classes)
    sigma_d = torch.eye(128) # matrix (d * d), d - embedding dimension
    M_w = torch.zeros((128,10)) # matrix (d * num_classes), d - embedding dimension
    estimate_sigma_d: bool = False # whether to estimate sigma_d from data or keep it fixed
    #for MFVI
    s_sq = 1.0  # weights variance
    sigma_sq = 1.0  # likelihood variance
    estimate_sigma_sq: bool = False # whether to estimate sigma_sq according to the formulas
    
    #outliaer filtering
    outlier_filtering: bool = False
    outlier_fine_weight: float = 0.3  # weight for the outlier punishment term in the acquisition function
    use_noisy_data: bool = False  # whether to include noisy data in the pool dataset
    save_chosen_images: bool = False
    
    # device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    seed: int = 42
    
    def save(self):
        with open(self.save_dir + "/" + "config.json", 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    def post_init(self): 
        self.save_dir += self.experiment_id
        os.makedirs(self.save_dir, exist_ok=False)
        open(self.save_dir + "/" + "accuracies.txt", "w").close()
        # self.save()
