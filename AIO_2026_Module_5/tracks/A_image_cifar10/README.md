# Track A: Image classification on CIFAR-10

Lessons covered: 02, 04, 06 (image part), 08, 11, 17, 12. See `../README.md` for the full track map.

| File | What it holds |
|---|---|
| `data.py` | `get_cifar10_loaders()`: CIFAR-10 loaders with optional z-score normalisation and augmentation |
| `models.py` | `CNN12` (4 blocks x 3 conv layers) with switches for init, activation, BatchNorm and residual blocks; `LeNetClassifier` (lesson 06) |
| `00_sanity_checks.ipynb` | Data and model shape checks |
| `04_how_to_train.ipynb` | Lesson 04 experiments |
| `06_lenet.ipynb` | Lesson 06: LeNet on MNIST and Cassava Leaf Disease |
| `checkpoints/` | Saved model weights (not committed) |
| `results/` | One JSON history per experiment, plus comparison plots |

## Lesson 04: making a deep CNN trainable

CNN12 baseline: no input normalisation, Glorot uniform init, ReLU, Adam (lr = 1e-3), batch size 64,
20 epochs, `torch.manual_seed(42)`. Each experiment changes exactly one thing from the baseline.
Accuracy reported at the final epoch.

![Train and test accuracy per experiment](results/04_comparison.png)

| Experiment | Change | Train acc | Test acc | Train-test gap | Epoch train acc reached 70% |
|---|---|---|---|---|---|
| Baseline | - | 9.8% | 10.0% | - | never |
| Z-score | `z_score=True` | 9.8% | 10.0% | - | never |
| Learning rate | `lr=1e-4` | 98.0% | 78.0% | 20.0 pts | 5 |
| He init | `init="he"` | 93.0% | 78.3% | 14.7 pts | 4 |
| SiLU | `activation=nn.SiLU` | 92.8% | 75.1% | 17.6 pts | 6 |
| **BatchNorm** | `use_bn=True` | 97.9% | **86.2%** | **11.7 pts** | 4 |
| Skip connection | `residual=True` | 97.2% | 74.5% | 22.6 pts | **3** |

### Observations

1. **BatchNorm gives the best result**: 86.2% test accuracy, about 8 points above the next
   technique, and also the smallest train-test gap (11.7 points). This matches the lesson reading,
   where BatchNorm had the highest validation accuracy (80-85%).
2. **Skip connections make the network learn fastest at the start.** Its train accuracy is 41.4%
   after epoch 1 and passes 70% by epoch 3, ahead of every other technique. The shortcut gives
   the gradient a path back to the early layers that does not go through every layer, which is
   exactly the problem the baseline had.
3. **Skip connections also overfit the most.** The train-test gap is the largest (22.6 points), and
   test loss climbs from its lowest point of 0.74 at epoch 5 to 1.52 at epoch 20, the biggest
   rise of all runs. Learning fast on the training set did not turn into better generalisation.
4. **Z-score normalisation alone did not rescue the network**, unlike in the reading (train
   accuracy above 95% there). Its loss curve is almost identical to the baseline's, which suggests
   the network collapses in the first few updates at lr = 1e-3 (likely dead ReLUs), so changing the
   input scale makes no difference. Lowering the learning rate, He init, SiLU and BatchNorm each
   avoid that collapse. Running z-score with a few other seeds would show whether this result is
   seed-dependent.
5. Every technique that worked takes train accuracy above 92%: depth was not the problem,
   optimisation was. All of them now overfit (gaps of 12-23 points), which is the topic of
   lesson 08 (CNN Generalization).

## Lesson 06: LeNet on MNIST and Cassava

`LeNetClassifier`: conv 6@5x5 (same) → avgpool → conv 16@5x5 → avgpool → FC 120 → 84 → classes.
Adam (lr = 2e-4), batch size 256, 10 epochs, seed 42. MNIST uses a 90/10 train/valid split with
mean/std computed on the train portion only.

| Dataset | Input | Params | Train acc | Valid acc | Test acc |
|---|---|---|---|---|---|
| MNIST | 1x28x28 | 61,706 | 97.4% | 97.1% | 97.4% |
| Cassava (5 classes) | 3x150x150 | ~2.4M (mostly `fc_1`) | 55.4% | 54.2% | 54.6% |

On Cassava the model predicts the majority class `cmd` (47% of train) for the first 4 epochs and
ends only ~8 points above that baseline. It underfits: train and valid accuracy are nearly equal
and both losses are still falling at epoch 10.
