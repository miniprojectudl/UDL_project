import torch
import torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm

def MC_prediction(config, model, loader):
    # print("MC prediction")
    model = model.to(config.device)
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout)):
            module.train(True)
    # all_probs = []
    all_outputs = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            outputs = torch.stack([model(inputs) for _ in range(config.num_mc_runs)], dim=0).cpu()
            # probs = torch.stack(outputs).mean(0)
            # all_probs.append(probs.cpu())
            all_outputs.append(outputs)
    # all_probs = torch.cat(all_probs, dim=0)
    all_outputs = torch.cat(all_outputs, dim=1).cpu()
    return all_outputs

def MC_eval_model(config, model, test_loader):
    # print("MC evaluation")
    model = model.to(config.device)
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout)):
            module.train(True)
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            outputs = [model(inputs) for _ in range(config.num_mc_runs)]
            output = torch.stack(outputs).mean(0)
            _, preds = output.max(1)
            total += targets.size(0)
            correct += (preds==targets).sum().item()
    
    test_acc = 100. * correct / total
    return test_acc

def MC_eval_model_deterministic(config, model, test_loader):
    # print("MC evaluation")
    model = model.to(config.device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            output = model(inputs)
            _, preds = output.max(1)
            total += targets.size(0)
            correct += (preds==targets).sum().item()
    
    test_acc = 100. * correct / total
    return test_acc

def MC_eval_criterion(config, model, test_loader, criterion):
    model = model.to(config.device)
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout)):
            module.train(True)
    loss = 0.0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            outputs = [model(inputs) for _ in range(config.num_mc_runs)]
            output = torch.stack(outputs).mean(0)
            loss += criterion(output, targets).item()
    
    return loss / len(test_loader)


def MC_eval_criterion_deterministic(config, model, test_loader, criterion):
    model = model.to(config.device)
    model.eval()
    loss = 0.0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            output = model(inputs)
            loss += criterion(output, targets).item()
    
    return loss / len(test_loader)


def get_features(config, feature_extractor, loader, train=True):
    feature_extractor = feature_extractor.to(config.device)
    feature_extractor.eval()
    all_features = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:

            inputs = inputs.to(config.device)
            features = feature_extractor(inputs).cpu()
            all_features.append(features)
            if train:
                all_targets.append(torch.nn.functional.one_hot(targets, num_classes=config.num_classes).float())
    all_features = torch.cat(all_features, dim=0).cpu()
    if train:
        all_targets = torch.cat(all_targets, dim=0).cpu()
    if train:
        return all_features, all_targets
    
    return all_features


def eval_regression(config, model, test_loader):
    criterion=nn.MSELoss()
    model.update_device(config.device)
    model.feature_extractor.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            outputs = model(inputs)
            loss = torch.sqrt(criterion(outputs, torch.nn.functional.one_hot(targets, num_classes=config.num_classes)))
            total_loss += loss.item()
            correct += (outputs.argmax(1) == targets).sum().item()
            total += targets.size(0)
    return total_loss / len(test_loader), 100. * correct / total