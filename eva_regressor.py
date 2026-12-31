"""Evaluate synthetic C-MAPSS windows using a downstream LSTM."""

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader, TensorDataset, random_split

from models.LSTM import LSTM
from utils import adjust_learning_rate_decay, get_time_dif, rmse, score_calculate

logger = logging.getLogger(__name__)


def train(config, model, train_iter, dev_iter, test_iter=None):
    print('model_name:{}  learning_rate:{}  window_size:{}  embedding:{}  '.format(
        config.model_name, config.lr, config.window_size, config.embedding)) 
    start_time = time.time()
    best_epoch = 15
    best_loss = float('inf') # 正无穷
    optimizer = torch.optim.Adam(model.parameters(), lr = config.lr)
    
    for epoch in range(config.eva_epoch):
        model.train()
        count,train_loss,dev_loss = 0,0,0
        lr = adjust_learning_rate_decay(optimizer,optimizer, epoch, config.lr)
        print('\nEpoch [{}/{}]'.format(epoch + 1, config.eva_epoch))
        for i, (trains, labels) in enumerate(train_iter):
            model.train()
            outputs = model(trains)
            model.zero_grad()
            loss = F.mse_loss(outputs, labels) 
            train_loss += loss
            loss.backward()
            optimizer.step()
            count += 1
            if count % (len(train_iter) // 5) == 0:                
                train_loss = train_loss.detach().cpu()/(len(train_iter) // 5)
                dev_loss, _ =  evaluate( model, dev_iter)
                test_loss, score_total = evaluate( model, test_iter)
                time_dif = get_time_dif(start_time)
                print('Learning Rate:{:.3e}   Train_Loss:{:.3f}   Dev_loss:{:.3f}   Test_Loss:{:.3f}   Score:{:.3f}   Time:{}'.format(lr, np.sqrt(train_loss),\
                                                                                                            dev_loss, test_loss, score_total, time_dif) )
                wandb.log({"Reg_train_Loss":train_loss, "Reg_test_Loss":test_loss})
                train_loss = 0  
                              
                if dev_loss < best_loss and epoch > 5:
                    best_loss = dev_loss
                    best_epoch = epoch
                    best_test_loss,best_score = test_loss, score_total 
                    torch.save(model, config.save_path)
                    print('*******imporove!!!********')
        if epoch - best_epoch >= 10:
            print('*******STOP!!!********')
            break      
    print('best_test_loss:{}  best_score:{}  '.format(best_test_loss,best_score)) 
    return best_test_loss, best_score
    
def evaluate(model, data_iter):
    """Return global RMSE and mean asymmetric score for scalar predictions."""
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for features, labels in data_iter:
            outputs = model(features)
            if outputs.numel() != labels.numel():
                raise ValueError("Prediction and target counts must match")
            predictions.append(outputs.detach().cpu().numpy().reshape(-1))
            targets.append(labels.detach().cpu().numpy().reshape(-1))

    if not predictions:
        raise ValueError("Evaluation requires at least one sample")

    # Preserve the precision of the original NumPy accumulation.
    predicted = np.concatenate(predictions).astype(np.float64, copy=False)
    actual = np.concatenate(targets).astype(np.float64, copy=False)
    if predicted.size == 0:
        raise ValueError("Evaluation requires at least one sample")
    if not (np.isfinite(predicted).all() and np.isfinite(actual).all()):
        raise ValueError("Predictions and targets must be finite")

    mean_score = score_calculate(predicted, actual) / predicted.size
    return rmse(predicted, actual), mean_score


# Zero-based C-MAPSS indices in the order expected by the LSTM.
_SENSOR_INDICES = (1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20)


def _regression_dataset(samples, device):
    """Build a tensor dataset with 14 sensor channels and one RUL per window."""
    features = torch.as_tensor(samples["data"]).detach()
    targets = torch.as_tensor(samples["label"]).detach()
    if features.ndim != 3 or features.shape[-1] not in (14, 21):
        raise ValueError("Expected [samples, time steps, 14 or 21 sensors]")
    sample_count, window_size, channels = features.shape
    if not sample_count or not window_size:
        raise ValueError("Samples and time steps must be non-empty")
    if targets.shape not in ((sample_count,), (sample_count, 1)):
        raise ValueError("Expected one target per window")
    if channels == 21:
        features = features[:, :, _SENSOR_INDICES]
    return TensorDataset(
        features.to(device=device, dtype=torch.float32),
        targets.reshape(-1, 1).to(device=device, dtype=torch.float32),
    )


def predictive_score_metrics(config, ori_data, generated_data):
    """Split generated windows 80/20 and evaluate on the original data."""
    generated = _regression_dataset(generated_data, config.device)
    test_dataset = _regression_dataset(ori_data, config.device)
    train_size = int(len(generated) * 0.8)
    if not train_size:
        raise ValueError("At least two generated samples are needed to split")
    train_dataset, dev_dataset = random_split(
        generated, [train_size, len(generated) - train_size]
    )
    logger.info(
        "Regressor windows: train=%d validation=%d test=%d",
        len(train_dataset), len(dev_dataset), len(test_dataset),
    )
    train_iter = DataLoader(train_dataset, batch_size=256, shuffle=True)
    dev_iter = DataLoader(dev_dataset, batch_size=64, shuffle=True)
    test_iter = DataLoader(test_dataset, batch_size=2048, shuffle=False)

    config.input_size = len(_SENSOR_INDICES)
    config.output_size = 1
    model = LSTM(config).to(config.device)
    return train(config, model, train_iter, dev_iter, test_iter)


if __name__ == "__main__":
    from utils import evaluation_archive
    from args import args
    from data import CMAPSSDataset

    legacy_name = f"syn_{args.dataset}_{args.model_name}_{args.window_size}.npz"
    archive = evaluation_archive(args, legacy_name)
    datasets = CMAPSSDataset.CMAPSSDataset(
        fd_number=args.dataset, sequence_length=args.window_size, deleted_engine=[1000]
    )
    data = datasets.get_train_data()
    original = {
        "data": datasets.get_feature_slice(data),
        "label": datasets.get_label_slice(data),
    }
    with np.load(archive) as generated, wandb.init(mode="offline"):
        predictive_score_metrics(args, original, generated)
