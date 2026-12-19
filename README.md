# Robust HVI-CIDNet: degradation-aware training for low-light image enhancement

Code, results and trained weights for the paper *"Degradation-aware training improves the noise and exposure robustness of HVI-CIDNet for low-light image enhancement"* (Muhammad Talha Rana, Saif Ur-Rehman, Abdullah Khan; Department of Computer Science, Air University, Islamabad).

HVI-CIDNet ([Yan et al., CVPR 2025](https://github.com/Fediory/HVI-CIDNet)) loses much of its quality when the dark input is slightly noisy or differently exposed. Keeping the network unchanged, we train it with
- **(A) degradation augmentation**: with probability 0.5 each, the dark input is scaled by U(0.5, 1.5) and Gaussian noise with sigma ~ U(0, 5)/255 is added, then rounded to 8 bits;
- **(B) an exposure loss**: L1 between 16x16-pooled max(R,G,B) of output and ground truth (weight 1).

Four models were trained with identical settings (LOLv1, 440 train / 45 validation pairs, seed 1, 300 epochs, batch 8, crop 256, one Tesla T4): M0 original, M1 = +A, M2 = +B, M3 = +A+B.

## Results (LOLv1 test set, 15 pairs, PSNR dB / SSIM / LPIPS)

| Condition | M0 (original) | M1 (+A) | M2 (+B) | M3 (+A+B) |
|---|---|---|---|---|
| clean | 23.84 / 0.849 / 0.115 | 24.11 / 0.847 / 0.123 | 23.43 / 0.836 / 0.135 | 23.77 / 0.845 / 0.126 |
| noise_s2 | 22.41 / 0.767 / 0.203 | 23.49 / 0.820 / 0.163 | 21.09 / 0.750 / 0.239 | 23.34 / 0.811 / 0.161 |
| noise_s5 | 18.21 / 0.414 / 0.599 | 22.38 / 0.757 / 0.246 | 18.60 / 0.445 / 0.568 | 22.26 / 0.750 / 0.251 |
| unseen_noise_s8 | 16.10 / 0.247 / 0.883 | 21.12 / 0.695 / 0.343 | 16.57 / 0.267 / 0.826 | 20.89 / 0.668 / 0.377 |
| bright_x0.50 | 20.01 / 0.799 / 0.209 | 22.49 / 0.815 / 0.168 | 21.39 / 0.795 / 0.212 | 22.73 / 0.820 / 0.173 |
| bright_x1.50 | 21.23 / 0.809 / 0.140 | 23.33 / 0.842 / 0.121 | 22.15 / 0.805 / 0.158 | 23.34 / 0.839 / 0.123 |

`noise_s5` = Gaussian noise sigma 5 on a 0-255 scale; `unseen_noise_s8` is outside the training range. Degradation augmentation gives the robustness gain; the exposure loss alone does not help. Full results: `results/`.

## Repository layout
| Path | Contents |
|---|---|
| `scripts/` | `prepare_split.py` (440/45 split), `train_project.py` (authors' training step + switches `--aug`, `--exp_weight`), `evaluate_robustness.py` (nine test conditions), `probe_limitations.py`, `common.py` |
| `tests/` | check that M0 reproduces the authors' training step exactly |
| `notebooks/` | Kaggle notebook (end-to-end: setup, training with resume, evaluation) and the Colab version |
| `results/` | summary and per-image test scores, split, limitation probe of the released weights |
| `logs/` | per-epoch training and validation logs of M0-M3 |
| `weights/` | final (epoch 300) CIDNet state dicts of M0-M3 |
| `figures/` | figures of the paper |

## How to run
1. Clone the authors' code at commit `eb43d7d91e9a336c66856824ff9e4603ae41f408`: `git clone https://github.com/Fediory/HVI-CIDNet` and `git checkout eb43d7d`.
2. Get LOLv1 from its authors ([Wei et al., BMVC 2018](https://daooshee.github.io/BMVC2018website/)); it is not redistributed here.
3. Easiest: run `notebooks/HVI_CIDNet_Project_Kaggle.ipynb` on Kaggle with a T4 GPU and internet on.
4. Evaluate the released models: `python scripts/evaluate_robustness.py --repo <HVI-CIDNet> --data <LOLdataset> --out test_eval --model M0=weights/M0_final_epoch300.pth --model M3=weights/M3_final_epoch300.pth`

## Credits
The HVI transform, CIDNet, losses, metrics and data transforms are by the HVI-CIDNet authors (MIT license); our scripts import their code unmodified and `train_project.py` copies their training step with two marked additions. LOLv1 is by Wei et al.
