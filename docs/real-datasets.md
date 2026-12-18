# Real datasets

The synthetic fab lets every result be checked against ground truth. `nandlake-real`
checks the same methods on public real data. Results from the last run are in
[real_results.json](real_results.json) and on the demo page (section 7).

## Get the data

The datasets are not redistributed here. Download them yourself and respect their licences.

| Dataset | Source | Licence | Used for |
|---------|--------|---------|----------|
| UCI SECOM | `https://archive.ics.uci.edu/ml/machine-learning-databases/secom/` (`secom.data`, `secom_labels.data`) | CC BY 4.0 | fail prediction from fab sensors |
| MixedWM38 | `Wafer_Map_Datasets.npz` (Wang et al., 2020; mirrored on Hugging Face) | see the original release | wafer-map pattern classification |
| WM-811K | MIR Lab or Kaggle (`LSWMD.pkl`) | see the original release | wafer-map classification (`load_wm811k`) |
| MVTec AD | `https://www.mvtec.com/company/research/datasets/mvtec-ad` | CC BY-NC-SA 4.0 | anomaly segmentation |
| ResNet-18 weights | Hugging Face `timm/resnet18.a1_in1k`, `model.safetensors` | Apache 2.0 | PatchCore backbone |

```bash
pip install -e ".[all,cnn]"
nandlake-real --secom data/real/secom \
              --mixedwm38 data/real/Wafer_Map_Datasets.npz \
              --mvtec data/real/mvtec --categories grid,tile,leather \
              --weights data/real/resnet18.safetensors \
              --out docs/real_results.json
nandlake-site --results data/results --out site --real docs/real_results.json
```

WM-811K is the better-known wafer-map set, but its official host serves plain HTTP only,
so this run used MixedWM38, which shares the pattern classes. `load_wm811k` reads the
Kaggle pickle if you have it.

## What the results show

**Wafer maps.** The radial and angular features classify real MixedWM38 single-pattern
maps almost perfectly when trained on real maps (macro-F1 about 0.98). Trained only on
synthetic maps, they transfer poorly (macro-F1 about 0.27). The reason is measurable: real
maps have about 8% background fails and patterns covering 20 to 30% of the wafer, against
about 1% and 3 to 8% in the generator. Calibrating `synth_maps` and the generator's spatial
signatures to real fallout is the next improvement.

**SECOM.** The same XGBoost model scores ROC-AUC about 0.70 under shuffled 5-fold
cross-validation and about 0.59 on a time-ordered 70/30 holdout. SECOM rows are in time
order and the process drifts, so shuffled validation leaks the future. This is why the
synthetic escape and risk models hold out whole lots.

**MVTec AD.** The hand-crafted `PadimLite` model relies on aligned, periodic array images
and per-position statistics. That suits NAND array inspection but not free textures, where
it reaches image AUROC of only about 0.7 on grid and tile. `nandlake.defects.patchcore` (an
ImageNet-pretrained ResNet-18 with a PatchCore memory bank, trained without defect labels)
reaches 0.84 to 1.00 image AUROC and 0.92 to 0.99 pixel AUROC on the same categories.
