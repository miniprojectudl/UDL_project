from torch.utils.data import DataLoader
from model_cnn import Analytic_model, MFVI_model
from outlier_score_model import OutlierScorer
from train import train_model
from eval import MC_eval_model, MC_prediction, MC_eval_model_deterministic, get_features, eval_regression
from acquisition_functions import random_func, max_entropy, bald, variation_ratio, mean_std
from choose_wd import choose_weights_decay
import random
import torch
from tqdm.auto import tqdm
import numpy as np

def acquisition_train(config, model_type, al_data, test_loader):

    choose_weights_decay(config, model_type, DataLoader(al_data.curr_train_dataset, batch_size=config.train_batch_size, shuffle=True), DataLoader(al_data.val_dataset, batch_size=config.train_batch_size, shuffle=True))

    
    outlier_scorer = None
    scores=None
    if config.outlier_filtering:
        outlier_scorer = OutlierScorer()
        features = get_features(config, outlier_scorer.feature_extractor, DataLoader(al_data.pool_dataset, batch_size=config.acq_batch_size, shuffle=False), train=False)
        outlier_scorer.train(features)
        

    accuracies = []
    print("------ dataset size:", len(al_data.curr_train_dataset), "------")
    model = model_type()
    model = train_model(config, model, al_data, test_loader)
    test_acc = MC_eval_model(config, model, test_loader)
    # print("")
    print(f'Test Accuracy: {test_acc:.2f}%')
    # print("")
    accuracies.append(test_acc)
    for i in tqdm(range(config.acq_steps)):

        print("Acquisition Step")
        if config.acq_func == 'random':
            new_ids = random_func(config, al_data.pool_dataset)
        else:
            if config.outlier_filtering:
                features = get_features(config, outlier_scorer.feature_extractor, DataLoader(al_data.pool_dataset, batch_size=config.acq_batch_size, shuffle=False), train=False)
                scores = outlier_scorer.compute_scores(features.cpu())
            outputs = MC_prediction(config, model, DataLoader(al_data.pool_dataset, batch_size=config.acq_batch_size, shuffle=False))
            if config.acq_func == 'max_entropy':
                probs = outputs.mean(0)
                new_ids = max_entropy(config, probs, scores=scores)
            elif config.acq_func == 'bald':
                new_ids = bald(config, outputs, scores=scores)
            elif config.acq_func == "variation_ratio":
                new_ids = variation_ratio(config, outputs)
            elif config.acq_func == "mean_std":
                new_ids = mean_std(config, outputs)

        al_data.update_curr_train(new_ids)

        print("------ dataset size:", len(al_data.curr_train_dataset), "------")

        if i % config.weight_decay_update_freq == 0 and i != 0:
            choose_weights_decay(config, model_type, DataLoader(al_data.curr_train_dataset, batch_size=config.train_batch_size, shuffle=True), DataLoader(al_data.val_dataset, batch_size=config.train_batch_size, shuffle=True))
        if config.retrain_between_acquisitions:
            model = model_type()
        model = train_model(config, model, al_data, test_loader)
        test_acc = 0.0
        if config.deterministic_test:
            test_acc = MC_eval_model_deterministic(config, model, test_loader)
        else:
            test_acc = MC_eval_model(config, model, test_loader)
        # print("")
        print(f'Test Accuracy: {test_acc:.2f}%')
        # print("")
        accuracies.append(test_acc)
    return accuracies



def acquisition_analytic_inference(config, al_data, test_loader):
    
    model = Analytic_model(config.sigma_c, config.sigma_d, config.M_w)

    outlier_scorer = None
    if config.outlier_filtering:
        outlier_scorer = OutlierScorer()
        phi_X, _ = get_features(config, model.feature_extractor, DataLoader(al_data.pool_dataset, batch_size=config.acq_batch_size, shuffle=False), config.device)
        outlier_scorer.train(phi_X)

    model = analytic_model_train(config, model, al_data)
    rmses = []
    accs = []
    test_loss, test_acc = eval_regression(config, model, test_loader)
    rmses.append(test_loss)
    accs.append(test_acc)
    print(f'Test RMSE: {test_acc:.2f}')
    for i in tqdm(range(config.acq_steps)):

        print("Acquisition Step")

        if config.acq_func == 'random':
            new_ids = random_func(config, al_data.pool_dataset)
        else:
            new_ids = get_analytic_acq_function(config, model, DataLoader(al_data.pool_dataset, batch_size=config.acq_batch_size, shuffle=False), outlier_scorer=outlier_scorer)

        al_data.update_curr_train(new_ids)

        print("------ dataset size:", len(al_data.curr_train_dataset), "------")

        model = analytic_model_train(config, model, al_data)
        test_loss, test_acc = eval_regression(config, model, test_loader)
        rmses.append(test_loss)
        accs.append(test_acc)
        print(f'Test RMSE: {test_loss:.2f}', f' Test Accuracy: {test_acc:.2f}%')
    return rmses, accs

    

    
def analytic_model_train(config, model, al_data):
    phi_X, targets = get_features(config, model.feature_extractor, DataLoader(al_data.curr_train_dataset, batch_size=config.train_batch_size, shuffle=False), config.device)
    if config.estimate_sigma_d:
        model.sigma_d = (phi_X.T @ phi_X) / phi_X.shape[0] + 1e-6 * torch.eye(phi_X.shape[1])
    sigma_d_inv = torch.linalg.inv(model.sigma_d).cpu()
    # print(sigma_d_inv.device, phi_X.device)
    model.K = torch.linalg.inv(sigma_d_inv + phi_X.T @ phi_X)
    tmp2 = phi_X.T @ targets + sigma_d_inv @ config.M_w
    model.M_post = model.K @ tmp2
    return model

def get_analytic_acq_function(config, model, loader, outlier_scorer=None):
    feature_extractor = model.feature_extractor.to(config.device)
    model.M_post = model.M_post.to(config.device)
    model.K = model.K.to(config.device)
    feature_extractor.eval()
    all_scores = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(config.device)
            features = feature_extractor(inputs)
            acq_score = torch.diag(features @ model.K @ features.T)
            if config.outlier_filtering:
                # print(acq_score)
                scores = outlier_scorer.compute_scores(features.cpu())
                # print(scores)
                acq_score *= config.outlier_fine_weight * scores.to(acq_score.device)
            all_scores.append(acq_score)
    all_scores = torch.cat(all_scores, dim=0).cpu()
    t, new_ids = torch.topk(all_scores, config.num_added_points)
    # print(t)
    return new_ids.tolist()
    

#####################################

def acquisition_MFVI_inference(config, al_data, test_loader):
    
    model = MFVI_model(config.s_sq, config.sigma_sq)
    model = MFVI_model_train(config, model, al_data)
    rmses = []
    accs = []
    test_loss, test_acc = eval_regression(config, model, test_loader)
    rmses.append(test_loss)
    accs.append(test_acc)
    print(f'Test RMSE: {test_acc:.2f}')
    for i in tqdm(range(config.acq_steps)):

        print("Acquisition Step")
        new_ids = get_MFVI_acq_function(config, model, DataLoader(al_data.pool_dataset, batch_size=config.acq_batch_size, shuffle=False))

        al_data.update_curr_train(new_ids)

        print("------ dataset size:", len(al_data.curr_train_dataset), "------")

        model = MFVI_model_train(config, model, al_data)
        test_loss, test_acc = eval_regression(config, model, test_loader)
        rmses.append(test_loss)
        accs.append(test_acc)
        print(f'Test RMSE: {test_loss:.2f}', f' Test Accuracy: {test_acc:.2f}%')
    return rmses, accs

def MFVI_model_train(config, model, al_data):
    phi_X, targets = get_features(config, model.feature_extractor, DataLoader(al_data.curr_train_dataset, batch_size=config.train_batch_size, shuffle=False), config.device)
    if config.estimate_sigma_sq and model.M_post is not None:
        n, c= targets.shape
        mse_part = torch.sum((targets - phi_X @ model.M_post.cpu())**2)
        S_sq = model.diag_sigma_post.unsqueeze(1).repeat(1, c).cpu()
        diag_SST = torch.sum(S_sq, dim=1)
        

        trace_part = torch.sum((phi_X ** 2) @ diag_SST.unsqueeze(1))

        model.sigma_sq = (mse_part + trace_part) / (n * c) + 1e-6
        # print(model.sigma_sq)
    tmp = torch.linalg.inv(model.sigma_sq / model.s_sq * torch.eye(phi_X.shape[1]) + phi_X.T @ phi_X)
    model.M_post = tmp @ phi_X.T @ targets
    model.diag_sigma_post = model.sigma_sq * torch.diag(torch.linalg.inv(phi_X.T @ phi_X + 1/ model.s_sq * torch.eye(phi_X.shape[1]))) ** 2
    return model

def get_MFVI_acq_function(config, model, loader):
    feature_extractor = model.feature_extractor.to(config.device)
    model.update_device(config.device)
    feature_extractor.eval()
    all_scores = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(config.device)
            features = feature_extractor(inputs)
            # print(features.shape)
            # print(model.diag_sigma_post.shape)
            acq_score = torch.diag(features @ torch.diag(model.diag_sigma_post) @ features.T)
            all_scores.append(acq_score)
    all_scores = torch.cat(all_scores, dim=0).cpu()
    t, new_ids = torch.topk(all_scores, config.num_added_points)
    # print(t)
    return new_ids.tolist()
    