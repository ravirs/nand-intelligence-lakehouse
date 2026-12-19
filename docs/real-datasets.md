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

**Wafer maps.** All three classifiers are tested on the same held-out 30% of real
MixedWM38 single-pattern maps:

| Trained on | Macro-F1 |
|------------|---------:|
| Synthetic maps, generator defaults | 0.27 |
| Synthetic maps, calibrated to the fab (`calibrate_profile`) | 0.89 |
| Real maps (70% split), the ceiling | 0.98 |

The default generator models a healthy WS1 line: about 1% background fails and compact
patterns. Real MixedWM38 maps have about 8% background fails on clean wafers, about 19%
around patterns, stronger and wider patterns, and smaller donut rings.
`wafermaps.calibrate_profile` estimates a `MapProfile` from summary statistics of the real
training split only: fail-rate percentiles by class, the lowest ring rate around patterns,
the centre-ring rate of Center wafers, the donut radius, and a width scale per class from
the excess fail area. It also measures where the densest patch of each Loc wafer sits (real
Loc clusters sit near the edge, at about 0.75 of the radius) and how dense it is, how patchy
Random fallout is, and how much Near-full wafers fall off at the edge. `synth_maps(...,
profile=...)` then draws maps from it, with elongated Loc clusters and clustered Random
fallout. No real map is used for training, and the test split is never looked at.

The first calibration (background, gain, widths, donut radius) reached 0.82. Loc (F1 0.69)
and Near-full (0.73) were the weak classes. Adding the Loc position, density and shape, the
Random clustering and the Near-full edge fall-off lifted Loc to 0.93, Near-full to 0.90 and
macro-F1 to 0.89. The weakest classes now are Center (0.77) and Donut (0.82).

**SECOM.** The same XGBoost model scores ROC-AUC about 0.70 under shuffled 5-fold
cross-validation and about 0.59 on a time-ordered 70/30 holdout. SECOM rows are in time
order and the process drifts, so shuffled validation leaks the future. This is why the
synthetic escape and risk models hold out whole lots.

**MVTec AD.** The hand-crafted `PadimLite` model relies on aligned, periodic array images
and per-position statistics. That suits NAND array inspection but not free textures, where
it reaches image AUROC of only about 0.7 on grid and tile. `nandlake.defects.patchcore` (an
ImageNet-pretrained ResNet-18 with a PatchCore memory bank, trained without defect labels)
reaches 0.84 to 1.00 image AUROC and 0.92 to 0.99 pixel AUROC on the same categories.
