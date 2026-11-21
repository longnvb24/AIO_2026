# Module 5 tracks

Course material stays in each lesson folder (`NN_.../docs/`). Practice code lives here,
grouped by shared data and pipeline so each lesson becomes one more experiment.

| Track | Lessons | Shared code | What changes per experiment |
|---|---|---|---|
| `common/` | all | `train.py` (train/evaluate loops), later `metrics.py` | |
| `A_image_cifar10/` | 02, 04, 06 (image part), 08, 11, 17, 12 | CIFAR-10 data module | CNN baseline → BN / He / SiLU / skip → dropout / augmentation → pretrained → ResNet / ConvNeXt |
| `B_text/` | 06 (text part), 10, 13, 14, 18 | tokenizer, vocabulary, DataLoader | CNN1D → RNN → LSTM → GRU → Transformer encoder → BERT |
| `C_time_series/` | 10, 13 (time-series parts) | sliding-window dataset | RNN → LSTM → GRU, scored with MAE / MSE |
| `D_metrics/` | 05, 07, 01 | `common/metrics.py` | applied inside A, B, C |
| `E_deployment/` | 03, 09, 15, 23 | one service, upgraded step by step | FastAPI → Docker → real server |
| `F_vqa/` | 16, 19, 20, 22, 23 | image encoder from A + text encoder from B | later |

Each track keeps a results table in its README: one row per experiment, same seed and epochs.
