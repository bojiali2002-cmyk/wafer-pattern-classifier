# Wafer Map Defect Pattern Classification

Can a small, interpretable set of die-level measurements help an engineer distinguish a scratch from a local cluster? This offline study classifies eight spatial patterns and **none** using 14 measurements and a 60-tree random forest. A historical PyTorch CNN provides a reference.

![Synthetic examples of the nine map labels](results/patterns.png)

## Results on the same 118,595 historical WM-811K maps

| Method | Correct type among 7,894 pattern maps | Any pattern detected | False alarms among 110,701 none | Macro F1 |
|---|---:|---:|---:|---:|
| Original CNN | 1,743 (22.08%) | 34.24% | 509 (0.46%) | 0.4160 |
| Spatial random forest | 5,805 (73.54%) | 89.69% | 3,498 (3.16%) | 0.6924 |

The forest correctly named 4,062 additional patterns and produced 2,989 additional false alarms. The exact-type measure counts misses as errors. It is **not overall accuracy**. True labels are rows in the [forest](results/forest.csv) and [CNN](results/cnn.csv) matrices.

**Limits.** The public test set informed earlier development. These are retrospective comparisons at different operating points. The forest missed 814 labeled patterns and misclassified another 1,275. Donut recall was 45.89%. When whole size bands were held out in separate retraining experiments, the pooled false alarm rate reached 19.99%. Product transfer requires fresh validation. Labels describe map patterns, not physical root causes, scrap decisions or measured yield gains.

## Run locally

Use Python 3.12 from the repository root. Load only trusted model and dataset files. The included model uses scikit-learn 1.10.0.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
python demo.py
python predict.py local/example.npy
jupyter lab
```

The demo is synthetic. Input is a 2D numeric NumPy array with 0 outside, 1 pass and 2 fail. The output includes the pattern and a decision margin. The margin is the largest pattern score minus the none score, not a calibrated probability. The validation threshold allows at most 73 false positives among 7,344 none maps. The historical test exceeded that rate.

### Learn in four notebooks

1. [Read maps and interpret class imbalance](notebooks/01_read_maps.ipynb)
2. [Compute spatial features](notebooks/02_spatial_features.ipynb)
3. [Train a forest and contrast CNN pooling](notebooks/03_train_and_compare.ipynb)
4. [Audit errors and adapt a bin export](notebooks/04_errors_and_transfer.ipynb)

Chinese explanations accompany English code. Each notebook runs independently without downloading WM-811K. Synthetic examples teach the mechanics. Aggregate results come from the historical study.

## Reproduce the forest from WM-811K

Obtain the [WM-811K wafer map dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) separately under its applicable terms. Keep the original row order and lot names. Use the trusted archive containing one LSWMD.pkl or the pickle itself.

```bash
python prepare.py /path/to/WM811K_source.zip
python train.py local/maps.csv
python check.py
python predict.py local/example.npy --model local/retrained
```

The loader handles legacy pandas pickle paths. Of 811,457 records, 172,950 had pattern labels. The official test boundary is preserved. The [frozen split list](results/lot_split.csv) identifies validation lots and eight training lots excluded for sharing raw or resized inputs with validation. Other official Training lots remain in training. Counts are 43,292 train, 10,869 validation, 118,595 test. The test retains all cases including duplicates. Seed 42, 60 trees, minimum leaf size 2, default feature subsampling, no class weights. The model uses density, radial position, connectivity, elongation, edge concentration and local contrast. See [wafer.py](wafer.py). The original CNN used padded 64×64 single-channel inputs, three convolutional blocks and global average pooling, inverse-frequency loss and argmax. It used 43,486 training maps before duplicate-lot exclusion. Only its evaluation matrix is included. Architecture alone cannot explain the performance difference.

## New data

Confirm bin definitions, retests, excluded sites and coordinate orientation with the process owner. See [company.py](company.py) and notebook 04. Put private files under local/ in an approved internal environment. Build one row per map using describe(), plus lot, role and label. Split by lot and time, check duplicate maps, and keep the final lots blind. Use the same nine labels only when definitions match. Run python train.py local/company.csv, then pass --model local/retrained for local inference. The example budget must be reviewed per product. Keep existing inspection in place while measuring misses, false alarms and review time. Never publish internal data, model artifacts, or notebook outputs containing such data.
