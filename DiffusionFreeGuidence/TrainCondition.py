"""Train and sample conditional diffusion models."""

from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import data.CMAPSSDataset as CMAPSSDataset
from DiffusionFreeGuidence import GaussianDiffusionSampler, GaussianDiffusionTrainer
from DiffusionFreeGuidence.Unet1D_TD import UNet1D_TD
from Scheduler import GradualWarmupScheduler


def _build_model(args, *, sampling=False):
    """Import dependencies only for the requested architecture."""
    if args.model_name == "DiffUnet":
        return UNet1D_TD(
            dim=32, dim_mults=(1, 2, 2), cond_drop_prob=0.2, channels=args.input_size
        ).to(args.device)
    if args.model_name == "DiffWave":
        from DiffusionFreeGuidence.diffwaveimputer import DiffWaveImputer

        return DiffWaveImputer(seq_length=args.window_size)
    if args.model_name == "SSSD":
        from DiffusionFreeGuidence.SSSD import SSSDS4Imputer

        return SSSDS4Imputer(seq_length=args.window_size, s4_lmax=args.window_size)
    if args.model_name == "tabddpm":
        from DiffusionFreeGuidence.tabddpm import MLPDiffusion

        return MLPDiffusion(
            d_in=14,
            num_classes=0,
            is_y_cond=True,
            window_size=args.window_size,
            rtdl_params={
                "d_layers": [128, 256, 256, 128],
                "dropout": 0.0 if sampling else 0.3,
            },
            dim_t=512,
        )
    if args.model_name == "csdi":
        from DiffusionFreeGuidence.csdi import diff_CSDI

        return diff_CSDI(inputdim=14)
    raise ValueError(f"Unknown model: {args.model_name}")


def train(args, train_data, train_label):
    device = args.device
    best_loss = 9999

    train_dataset = TensorDataset(train_data.permute(0,2,1).to(device), train_label.to(device))
    dataloader= DataLoader(dataset=train_dataset, batch_size=256, shuffle=True)
    
    net_model = _build_model(args)
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(net_model.parameters(), lr=args.lr, weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=args.epoch, eta_min=0, last_epoch=-1)
    warmUpScheduler = GradualWarmupScheduler(optimizer=optimizer, multiplier=args.multiplier,
                                             warm_epoch=args.epoch // 10 + 1, after_scheduler=cosineScheduler)
    trainer = GaussianDiffusionTrainer(
        net_model, beta_1=1e-4 ,beta_T=0.028, T=args.T, schedule_name = args.schedule_name, loss_type=args.loss_type ).to(device)

    # start training
    for e in range(args.epoch):
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            loss_list=[]
            for images, labels in tqdmDataLoader:
                # train
                b = images.shape[0]
                optimizer.zero_grad()
                x_0 = images.to(device)
                labels = labels.to(device)
                if np.random.rand() < 0.1:
                    labels = torch.zeros_like(labels).to(device)
                loss = trainer(x_0, labels).sum() / b ** 2.
                loss_list.append(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net_model.parameters(), args.grad_clip)
                optimizer.step()
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": e,
                    "loss: ": sum(loss_list)/len(loss_list),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })
        warmUpScheduler.step()
        current_loss = sum(loss_list)/len(loss_list)
        wandb.log({"Diffusion_Loss":current_loss})
        if e > 5 and current_loss < best_loss:
            torch.save(net_model.state_dict(), args.model_path)
            print('*******imporove!!!********')

def sample(args, train_label = None):
    if train_label is None:
        datasets = CMAPSSDataset.CMAPSSDataset(fd_number=args.dataset, sequence_length=args.window_size ,deleted_engine=[1000])
        train_data = datasets.get_train_data()
        train_label = datasets.get_label_slice(train_data)        
    device = args.device
    # load model and evaluate
    with torch.no_grad():
        net_model = _build_model(args, sampling=True)
        ckpt = torch.load(args.model_path, map_location=device)
        net_model.load_state_dict(ckpt)
        print("model load weight done.")
        net_model.eval()
        sampler = GaussianDiffusionSampler(
            net_model,  beta_1=1e-4 ,beta_T=0.028, T=args.T, w=args.w, schedule_name = args.schedule_name).to(device)
        # Sampled from standard normal distribution
        noisydata = torch.randn(
            size=[train_label.shape[0], args.input_size, args.window_size], device=device)
        if args.sample_type == 'ddpm':
            sampledata = sampler(noisydata , train_label.to(device)).permute(0,2,1)      
        if args.sample_type == 'ddim':  
            sampledata = sampler.sample_backward(noisydata ,device,  train_label.to(device)).permute(0,2,1)  
        Path(args.syndata_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.syndata_path,data=sampledata.cpu().numpy(), label =  train_label.cpu().numpy())
    return sampledata