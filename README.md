# Hybrid Quantum-Classical Deep Learning for Dental Caries Classification

Class-specific V-GAN augmentation + fixed 4-qubit quanvolutional feature extractor (PennyLane) + compact spatial CNN (TensorFlow/Keras) for binary caries classification on 28x28 grayscale dental image patches.

> **Status: exploratory research code.** Results from the original notebook are internal estimates only. They are **not** evidence of generalization, quantum advantage, or clinical readiness. See "Known limitations" and "Roadmap".

## Pipeline

1. **Preprocessing**: grayscale, area-interpolated resize to 28x28, scale to [0, 1].
2. **Augmentation**: two independent vanilla GANs (healthy / caries), 2,800 synthetic images per class.
3. **Quantum feature extraction**: non-overlapping 2x2 patches -> RY angle embedding -> 2 fixed random RY layers + linear CNOT chain -> Pauli-Z expectations -> 14x14x4 feature maps (`default.qubit`, noise-free simulation, no trainable quantum parameters).
4. **Classifier**: spatial CNN (Input BN, Conv32, Conv64, GAP, Dense 256/128, softmax), 71,410 parameters.
5. **Evaluation**: 5-fold stratified cross-validation.

## Repository structure

```
.
├── data/                 # not tracked; see "Data" below
├── src/
│   ├── preprocess.py     # resize, normalize, modality filter, perceptual-hash dedup
│   ├── vgan.py           # class-specific V-GAN training and sampling
│   ├── quanv.py          # fixed quanvolutional feature extractor
│   ├── classifier.py     # spatial CNN
│   ├── controls.py       # classical baselines (raw pixels, learned Conv2D(4), random classical map)
│   ├── evaluate.py       # metrics, bootstrap CIs, McNemar / DeLong tests
│   └── splits.py         # grouped, nested splitting
├── notebooks/            # original exploratory notebook
├── configs/              # YAML experiment configs
├── results/              # logged metrics and figures
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10.12, TensorFlow 2.14.0, NumPy 1.26.4, PennyLane 0.38.0.

## Data

The dataset is not included. Document its source, license, and ethics approval or waiver before use. Place images in `data/` as `healthy/` and `caries/` subfolders. Note that the original cohort contains mixed imaging modalities and has no patient or parent-radiograph IDs; the preprocessing step is intended to filter and deduplicate it.

## Usage

```bash
python -m src.preprocess --config configs/default.yaml
python -m src.vgan       --config configs/default.yaml   # trained inside each training fold
python -m src.quanv      --config configs/default.yaml
python -m src.classifier --config configs/default.yaml
python -m src.evaluate   --config configs/default.yaml
```

## Original exploratory results (pooled V-GAN protocol)

| Metric | Mean +/- SD (5 folds) |
|---|---|
| Accuracy | 98.12 +/- 0.35 % |
| Sensitivity | 98.59 +/- 0.29 % |
| Specificity | 97.65 +/- 0.58 % |
| MCC | 0.9625 +/- 0.0070 |

These were obtained with GAN training before fold splitting, early stopping on the validation fold, and evaluation on partly synthetic images (84% of the data). Treat them as optimistic upper bounds.

## Known limitations

- V-GAN trained on pooled data before splitting (leakage).
- Validation fold also used for early stopping; no untouched test set.
- Patch-level splitting without parent-radiograph IDs.
- Mixed imaging modalities and near-duplicate images in the source data.
- Synthetic fidelity checked only by intensity histograms.
- No matched classical baseline, so the contribution of the quantum stage is unmeasured.
- Single random seed for the circuit weights and GANs.

## Roadmap (this update)

- [ ] Modality filtering and perceptual-hash deduplication
- [ ] Grouped splitting by parent radiograph
- [ ] Fold-isolated V-GAN training
- [ ] Nested validation split for early stopping; real-image-only test evaluation
- [ ] Classical controls: raw pixels, learned 2x2 stride-2 Conv2D(4), fixed random classical map
- [ ] Circuit depth sweep (L = 1-4) with >= 10 weight seeds
- [ ] Alternative imbalance baselines: class weights, oversampling, classical augmentation
- [ ] GAN fidelity: nearest-neighbour memorization test, KID
- [ ] Bootstrap / Wilson 95% CIs, McNemar and DeLong tests
- [ ] External validation on an independent bitewing cohort
- [ ] Log hardware, seeds, and full library versions

## Citation

```
[Authors], "Hybrid Quantum-Classical Deep Learning for Dental Caries Detection
Using GAN-Based Data Augmentation and Spatial Quantum Feature Extraction,"
[Venue], [Year]. [DOI / arXiv]
```

## License

[Choose a license, e.g. MIT or Apache-2.0, and confirm it is compatible with the dataset license.]

## Disclaimer

Research use only. Not a medical device and not validated for clinical use.
