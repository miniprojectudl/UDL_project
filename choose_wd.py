from tqdm import tqdm
from model_cnn import BCNN
from eval import MC_eval_model, MC_eval_model_deterministic
import torch
import torch.nn as nn


def choose_weights_decay(config, model_type, train_loader, val_loader):

    weight_decays = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    best_wd = None
    best_acc = 0.0

    for wd in weight_decays:
        # print('Decay:', wd)
        model = model_type()
        model = model.to(config.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=wd)

        for epoch in range(config.epochs):
            model.train()
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(config.device), targets.to(config.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
        val_acc = 0.0
        if config.deterministic_test:
            val_acc = MC_eval_model_deterministic(config, model, val_loader)
        else:
            val_acc = MC_eval_model(config, model, val_loader)
        
        print(f'Weight Decay: {wd} | Validation Accuracy: {val_acc:.2f}%')

        if val_acc > best_acc:
            best_acc = val_acc
            best_wd = wd

    decays = config.weight_decay
    decays.append(best_wd)
    config.weight_decay = decays
    config.save()
    print(f'Best Weight Decay: {best_wd} with Validation Accuracy: {best_acc:.2f}%')
    return best_wd