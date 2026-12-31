# Diff-MTS: Temporal-Augmented Conditional Diffusion Model For Industrial Time Series

Source codes for the paper "Diff-MTS: Temporal-Augmented Conditional Diffusion-Based AIGC for Industrial Time Series Toward the Large Model Era": [Diff-MTS](https://ieeexplore.ieee.org/document/10697287) [IEEE Transactions on Cybernetics] by Lei Ren, Haiteng Wang, Yuanjun Laili.

Diff-MTS is a novel diffusion-based AIGC model tailored for industrial multivariate time series (MTS). It leverages temporal augmentation and adaptive diffusion techniques to generate high-quality synthetic data, addressing challenges in industrial data generation, including data scarcity, unstable training in GANs, and complex temporal dependencies.

![Example Image](weights/framework.png)


## Usage

Run the commands below from the repository root. The four C-MAPSS subsets
are included in `data/`. Use a Python 3.10 environment and install a PyTorch
build that supports your CPU or GPU before installing the other dependencies.

```bash
git clone https://github.com/Dolphin-wang/Diff-MTS.git
cd Diff-MTS
python -m pip install -r requirements.txt
python -m unittest discover -v
```

### Train, sample and evaluate

```bash
python MainCondition.py --epoch 50 --dataset FD001 --lr 2e-3 --state all --model_name DiffUnet --T 500 --window_size 48 --sample_type ddpm --input_size 14
```

The run saves the diffusion checkpoint under `weights/` and the generated
windows under `weights/syn_data/`. W&B logs stay offline. Use `--state sample`
with an existing checkpoint or `--state eval` with an existing sample archive.
Match the dataset, model, window size and sampling settings to the run.
Back up previous outputs before repeating a run with the same filenames.

The existing checkpoint rules start at zero-based epoch 6. Use at least
7 training epochs and 7 regression epochs. The regressor trains on 80% of
the generated windows and selects checkpoints on the remaining 20%.
The main pipeline reports RMSE and score on the real test windows.

### Optional components

- For SSSD, install `python -m pip install -r requirements-sssd.txt`.
- The standalone CSDI module expects four-dimensional inputs and conditioning
  tensors. It does not implement the three-dimensional DiffUnet training interface.
- The legacy CSV loaders in `data/data_process.py` require separately prepared
  normalized CSV files. The main pipeline reads the bundled text files directly.

## Citation
If you find this code helpful, please cite our paper:
```
@article{ren2024diff,
  title={Diff-MTS: Temporal-Augmented Conditional Diffusion-Based AIGC for Industrial Time Series Toward the Large Model Era},
  author={Ren, Lei and Wang, Haiteng and Laili, Yuanjun},
  journal={IEEE Transactions on Cybernetics},
  year={2024},
  publisher={IEEE}
}
```
```
Ren L, Wang H, Laili Y. Diff-MTS: Temporal-Augmented Conditional Diffusion-Based AIGC for Industrial Time Series Toward the Large Model Era[J]. IEEE Transactions on Cybernetics, 2024.
```

## Acknowledgment

Thanks for the [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) project for their contributions to this project.

