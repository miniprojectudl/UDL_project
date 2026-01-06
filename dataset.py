import random
from torch.utils.data import Dataset
import numpy as np
import matplotlib.pyplot as plt
import os

class ALDataset(Dataset):
    def __init__(self, data, targets, ids):
        self.data = data
        self.targets = targets
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self.data[self.ids[idx]], self.targets[self.ids[idx]]
    
    def add_ids(self, new_ids):
        self.ids.extend(new_ids)

    def delete_ids(self, del_ids):
        del_set = set(del_ids)
        self.ids = [i for i in self.ids if i not in del_set]

    def get_base_ids(self, relative_ids):
        return [self.ids[id] for id in relative_ids]
    
class ALData():
    def __init__(self, config, base_dataset, start_size=20, val_size=100, save_chosen_images=False):
        self.config = config
        self.base_dataset = base_dataset
        self.pool_indices = list(range(len(base_dataset)))
        
        if self.config.save_chosen_images:
            with open(config.save_dir + "/" + "outliers_num.txt", 'a') as file:
                file.write("Number of outliers chosen at each acquisition step:\n")
                file.flush()
                os.fsync(file.fileno())
    
        # creating balanced validation

        class_masks = []
        for cls in range(10):
            class_masks.append(self.base_dataset.targets == cls)
        start_ids = []
        for cls in range(10):
            cls_ids = np.array(range(self.base_dataset.targets.shape[0]))[class_masks[cls]]
            cls_val = np.random.choice(cls_ids, start_size // 10, replace=False)
            start_ids.extend(cls_val)
            mask = np.isin(self.base_dataset.targets, cls_val)
            class_masks[cls] = class_masks[cls] & ~mask

        self.start_train_dataset = ALDataset(data = base_dataset.data.float()[:,None,:,:]/255.0, targets=base_dataset.targets, ids=start_ids)
        self.curr_train_dataset = ALDataset(data = base_dataset.data.float()[:,None,:,:]/255.0, targets=base_dataset.targets, ids=start_ids)

        pool_ids = list(set(range(base_dataset.data.shape[0])) - set(start_ids))
        ids = np.random.choice(pool_ids, val_size, replace=False)
        self.val_dataset = ALDataset(data = base_dataset.data.float()[:,None,:,:]/255.0, targets=base_dataset.targets, ids=ids)
        

        pool_ids = list(set(pool_ids) - set(ids))
        self.pool_dataset = ALDataset(data = base_dataset.data.float()[:,None,:,:]/255.0, targets=base_dataset.targets, ids=pool_ids)

    def update_curr_train(self, new_ids):
        base_ids = self.pool_dataset.get_base_ids(new_ids)
        if self.config.save_chosen_images:
            num_outliers = 0
            for i in base_ids:
                is_outlier = self.base_dataset.noisy_mask[i].item()
                if is_outlier:
                    num_outliers += 1
                # img = self.base_dataset.data[i].float()/255.0
                # label = self.base_dataset.targets[i].item()
                # plt.figure(figsize=(2, 2))
                # plt.imshow(img.numpy(), cmap='gray')
                # plt.axis('off')
                # plt.title(f'Label: {label}')
                
                # filename = os.path.join(self.config.save_dir, f'img_{i}_label_{label}.png')
                # plt.savefig(filename, bbox_inches='tight', pad_inches=0)
                # plt.close()
            with open(self.config.save_dir + "/" + "outliers_num.txt", 'a') as file:
                file.write(num_outliers.__str__() + '\n')
                file.flush()
                os.fsync(file.fileno())
        self.curr_train_dataset.add_ids(base_ids)
        self.pool_dataset.delete_ids(base_ids)

    