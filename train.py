import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from eval import MC_eval_criterion, MC_eval_criterion_deterministic



def train_model(config, model, al_data, log=True):
    train_loader = DataLoader(al_data.curr_train_dataset, batch_size=config.train_batch_size, shuffle=True)
    # print("Training model")
    model = model.to(config.device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay[-1])
    prev_loss = 1e9
    
    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        if log:
            print(f'Epoch {epoch+1}/{config.epochs} | '
                    f'Loss: {(train_loss/len(train_loader)):.4f}', end='\r')
                
        if config.early_stop:
            val_loss = 0.0
            if config.deterministic_test:
                val_loss = MC_eval_criterion_deterministic(config, model, DataLoader(al_data.val_dataset, batch_size=config.train_batch_size, shuffle=False), criterion)
            else:
                val_loss = MC_eval_criterion(config, model, DataLoader(al_data.val_dataset, batch_size=config.train_batch_size, shuffle=False), criterion)
            if abs(val_loss - prev_loss) > config.epsilon:
                prev_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= config.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
    print("")
    # print("")

    
    return model

