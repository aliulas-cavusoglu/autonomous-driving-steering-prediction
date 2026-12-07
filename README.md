# End-to-End Steering Angle Prediction for Autonomous Driving

An end-to-end computer vision model for autonomous driving: a convolutional neural network maps a single camera frame directly to a steering command, learned from human driving data (behavioral cloning). Two architectures are benchmarked on the same data: **PilotNet** trained from scratch and a **ResNet18 with ImageNet transfer learning**.

**Highlights**
- Best model: PilotNet with a tuned camera-sampling strategy, **test RMSE 0.255** (vs. 0.289 for the baseline CNN).
- Key insight: **the training-data sampling strategy had a larger impact than the model architecture**; the same PilotNet ranged from 0.409 to 0.255 test RMSE depending on it.
- Transfer learning study: 10 controlled experiments on a ResNet18 backbone (head design, partial fine-tuning, hyperparameter sweep, test-time augmentation, ensembling), with an analysis of why validation gains did not carry over to the test set.

**Tech stack:** Python, PyTorch, torchvision, NumPy, pandas, Matplotlib · GPU training on Kaggle with mixed precision (FP16)

## Results at a glance

| Model | Approach | Result |
|---|---|---|
| Baseline CNN | 2 convolutional layers | test RMSE 0.289 |
| **PilotNet** | trained from scratch, tuned camera sampling (80/10/10, ±0.10) | **test RMSE 0.255** (best) |
| ResNet18 | ImageNet transfer learning, fine-tuned `layer3` | validation RMSE 0.300; did worse than PilotNet on test |

![Predicted vs. true steering angle](assets/predictions_vs_truth.png)

*ResNet18 (R4) on the validation set.* **Left:** the human driver steers in short pulses (keyboard-style input), and the model outputs a smoothed version of the same command. **Right:** predictions track the direction of every turn but under-steer on sharp ones: for true angles with |angle| ≥ 0.5 the mean predicted magnitude is 0.40 against 0.84, and right turns are under-steered more than left turns. The PilotNet notebook does not keep its prediction outputs, so the figure shows ResNet18.

## Problem statement

![Sample frame](assets/sample_frame.png)

- **Input:** one 66×200 RGB frame from a simulated car.
- **Output:** one steering angle in [-1, 1] (regression).
- **Training data:** 21,384 driving scenes, each recorded by three cameras (center, left, right), so 64,152 training frames.
- **Validation / test:** 4,362 and 3,781 single frames.
- **Metric:** MSE for training and model selection; RMSE on the held-out test set.
- **Difficulty:** most frames are straight driving (angle ≈ 0), but sharp turns (|angle| ≥ 0.5) cause most of the error: they are 23% of the validation frames but 92% of the error of a model that always predicts 0. That trivial model already scores a validation MSE of 0.181, so a useful model has to get the turns right.

**Data augmentation:** the side cameras act as extra training data. A frame from the left camera looks like the car has drifted left, so it is labeled with a corrected angle (center angle + correction), which teaches the model to recover toward the lane center. Random horizontal flips (with the angle negated) and color jitter add more variety.

## Approach

| | PilotNet | ResNet18 (frozen) |
|---|---|---|
| Idea | Architecture NVIDIA designed for exactly this task and input size (66×200) | Reuse features learned on ImageNet; train only a small head |
| Training | From scratch, all 252k parameters | Backbone frozen up to `layer3`; 12.6k trainable head parameters (2.1M when `layer3` is fine-tuned) |
| Question | How far does a small, task-specific architecture go? | Do general-purpose pretrained features transfer to driving images? |
| Notebook | [`01_pilotnet.ipynb`](01_pilotnet.ipynb) | [`02_resnet18_study.ipynb`](02_resnet18_study.ipynb) |

Both are compared against a simple baseline: a two-layer CNN. Each model's validation and test predictions are exported in the same format, so the two can also be blended.

## Results

### PilotNet vs ResNet18

| | PilotNet (best run, P3) | ResNet18 (best run, R4) |
|---|---|---|
| Trained from | scratch | ImageNet, frozen backbone + fine-tuned `layer3` |
| Camera sampling (center / left / right) | 80% / 10% / 10% | equal thirds |
| Side-camera correction | ±0.10 | ±0.20 |
| Result | **test RMSE 0.255** | validation RMSE 0.300 (MSE 0.0901); weaker than PilotNet on test, with predictions biased to the right |

The two best runs differ in more than the architecture: the ResNet18 study kept the starting setup (equal thirds, ±0.20), while PilotNet was tuned to 80/10/10 with ±0.10. The PilotNet experiments below show how strongly this setting matters (0.409 → 0.255 for the same architecture), so it likely explains much of the gap; retraining ResNet18 with the tuned sampling is the open test.

### PilotNet: camera-sampling experiments (test RMSE)

| Run | Model | Camera sampling (center / left / right) | Side-camera correction | Test RMSE |
|---|---|---|---|---:|
| starter | Baseline CNN (2 conv layers) | equal thirds | ±0.20 | 0.289 |
| P1 | PilotNet | equal thirds | ±0.20 | 0.409 |
| P2 | PilotNet | 80% / 10% / 10% | ±0.20 | 0.260 |
| **P3** | **PilotNet** | **80% / 10% / 10%** | **±0.10** | **0.255** |

### ResNet18: ablations (validation MSE)

TTA = average of the prediction and the negated prediction on the mirrored frame.

| Run | What changes | Val MSE | Val MSE (TTA) |
|---|---|---:|---:|
| Baseline CNN | 2 conv layers, 15 epochs | ≈ 0.110 | – |
| R1 | frozen ResNet18, global-average-pool head | 0.0945 | 0.0934 |
| R2 | pooled to a 3×8 grid, keeps left/right position | 0.0950 | 0.0925 |
| R3 | 41-bin steering distribution (MSE + 0.1·cross-entropy) | 0.0961 | 0.0954 |
| **R4** | **R1 + fine-tune `layer3`** | **0.0921** | **0.0901** |
| S1–S5 | sweep on R4: backbone learning rate, weight decay, batch size | 0.0920–0.0929 | 0.0915–0.0926 |
| Ensemble | mean of R4, S3, S4, R1, R2 | – | 0.0903 |

![ResNet18 head comparison](assets/resnet18_runs.png)

## Key findings

1. **Camera sampling beat architecture.** With equal-thirds sampling and a ±0.20 correction, PilotNet was *worse* than the two-layer baseline (0.409 vs 0.289). Drawing the center camera 80% of the time cut the test RMSE to 0.260, and halving the correction to ±0.10 brought it to 0.255, the best result. A likely reason: with two-thirds of the frames coming from side cameras with a large correction, the model learns steering that is too strong for the center view it sees at test time.
2. **ResNet18's validation score did not carry over to test.** R4 reached a validation MSE of 0.0901, but it was trained with equal thirds and ±0.20, the setting that also hurt PilotNet. On the test set its predictions were biased to the right (mean +0.08 where ≈ 0 is expected), and it did worse than PilotNet.
3. **Pretrained features did not replace a good training setup.** On validation, ResNet18 beat the small baseline (0.0945 with the frozen backbone and 0.0901 with `layer3` fine-tuned and TTA, vs ≈ 0.110), but a 252k-parameter network trained from scratch with the right camera sampling did better on test.
4. **Inside the ResNet18 study, fine-tuning gave the largest gain, and it was still modest.** Fine-tuning `layer3` improved validation MSE from 0.0934 to 0.0901 (with TTA), but the model overfits after two epochs. The head design (R1 vs R2), the distribution head (R3), the hyperparameter sweep and the ensemble each changed validation MSE by at most 0.0025, which is smaller than the epoch-to-epoch swings of a single run (typically 0.002–0.005, once 0.013).
5. **Flip TTA never hurt.** It lowered validation MSE in all nine runs, by 0.0001–0.0025 (0.0020 for R4), at the cost of a second forward pass.
6. **Selecting on validation alone is risky.** Picking the best of about ten runs and their best epochs on the same validation set made the ResNet18 score optimistic.

**Next steps:** retrain ResNet18 with 80/10/10 sampling, a ±0.10 correction and stronger brightness augmentation, then compare it with PilotNet again and test a blend of the two.

## Repository structure

```
├── 01_pilotnet.ipynb          # PilotNet + camera-sampling experiments, blend section
├── 02_resnet18_study.ipynb    # frozen ResNet18: head ablations, fine-tuning, sweep, TTA, ensemble
├── assets/                    # figures used in this README
├── requirements.txt
└── README.md
```

`01_pilotnet.ipynb` is saved without outputs; `02_resnet18_study.ipynb` keeps the outputs of the original Kaggle run.

## Reproducing the results

The notebooks run on Kaggle with a GPU.

1. Open a notebook on Kaggle (*File → Import Notebook*).
2. Attach the datasets [imitation-learning-train](https://www.kaggle.com/datasets/saeedvarastehyazdi/imitation-learning-train) and [imitation-learning-test](https://www.kaggle.com/datasets/saeedvarastehyazdi/imitation-learning-test). The data is not included in this repository.
3. Turn on a GPU accelerator and run the cells in order. A 25-epoch ResNet18 run takes about 5 minutes on Kaggle's GPU.

For PilotNet, choose the experiment (`starter`, `P1`, `P2`, `P3`) in the settings cell. To blend the two models, run the ResNet18 notebook's export cell (`resnet18_val.csv`, `resnet18_test.txt`), then the ensemble section at the end of `01_pilotnet.ipynb`.

## Author

**Ali Ulas Cavusoglu** — MSc Data Science & AI Strategy, emlyon business school

Built on a Kaggle dataset of 21,384 three-camera driving scenes (64k training frames) provided for the *Deep Learning* course.

## References

- M. Bojarski et al., [*End to End Learning for Self-Driving Cars*](https://arxiv.org/abs/1604.07316), 2016 (PilotNet).
- K. He et al., [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385), 2015 (ResNet).
- E. Imani and M. White, [*Improving Regression Performance with Distributional Losses*](https://proceedings.mlr.press/v80/imani18a.html), ICML 2018 (R3 distribution head).
