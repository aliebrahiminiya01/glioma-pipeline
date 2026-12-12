# Glioma pipeline: segmentation → radiomics → grade and survival

Do automatic tumor masks work as well as expert masks for radiomics?

A 2D U-Net segments the tumor, PyRadiomics extracts shape features, and downstream models
predict glioma grade (LGG vs HGG) and overall survival. BraTS 2020 contains 369 patients
(293 HGG, 76 LGG), with survival data for a subset of HGG patients.

This connects the [brain tumor segmentation](https://github.com/aliebrahiminiya01/brain-tumor-segmentation-unet)
and [glioma grade radiomics](https://github.com/aliebrahiminiya01/glioma-grade-radiomics) projects.

## Results

### Grade prediction

ROC AUC from pooled outer-fold predictions on 369 patients.

| Training masks | Test masks | ROC AUC (95% CI) |
| --- | --- | --- |
| Expert | Expert | 0.951 (0.915–0.982) |
| U-Net | U-Net | 0.886 (0.827–0.938) |
| Expert | U-Net | 0.846 (0.787–0.900) |

For the same automatic test masks, training on automatic masks yielded higher AUC
than training on expert masks in this cohort.

![ROC curves for the three grade prediction comparisons](results/figures/grade_roc.png)

### Survival prediction

Cox models evaluated on 236 patients with survival data. Each imaging model adds
volume or shape features to the age and extent-of-resection baseline.

| Predictors added to the clinical baseline | Mask source | C-index (95% CI) |
| --- | --- | --- |
| Clinical baseline | — | 0.619 (0.579–0.660) |
| Volumes | Expert | 0.628 (0.588–0.668) |
| Volumes | U-Net | 0.611 (0.569–0.652) |
| Shape | Expert | 0.634 (0.593–0.673) |
| Shape | U-Net | 0.629 (0.583–0.670) |

The survival intervals overlap substantially. Both tables use patient-level
bootstrap intervals with the fitted models held fixed. See the [grade results](results/grade_auc.csv)
and [survival results](results/survival_c_index.csv) for the numerical outputs.

## Evaluation

Each outer fold is held out from every segmentation fit and checkpoint selection used
for that split. The downstream model sees the following automatic masks:

| Patients | Folds excluded when fitting their segmenter |
| --- | --- |
| Outer test fold | The outer test fold |
| A downstream training fold | The outer test fold and the training patients' own fold |

A pair of exclusions is shared by two outer splits. With three folds, this requires
six U-Net fits. Models are trained for 10 epochs by default and select the checkpoint
using only validation patients from the permitted folds. The pipeline records those
patient lists and checks them before using a checkpoint.

The grade notebook compares three mask combinations for LASSO logistic regression.
For Cox survival it compares age and resection alone with models using volume or shape
features. Model fitting and feature preprocessing happen inside each outer split.
New grade and survival results go to `runs/nested/evaluation/` by default.

The segmentation notebook and [per-patient Dice table](results/dice_per_patient.csv)
describe the automatic masks used for each outer test fold. The grade and survival
tables above come from the nested evaluation, which also generates separate masks
for downstream training.

BraTS 2020 grade is associated with data source, and survival is available for only a
subset of HGG patients. The same BraTS cohort was previously used for exploratory
feature selection, so performance on independent cohorts still requires validation.

## Run the nested evaluation

From the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/pip install "numpy<2" setuptools wheel versioneer
.venv/bin/pip install --no-build-isolation pyradiomics==3.0.1
.venv/bin/pip install -r requirements.txt
```

If you have not cloned the radiomics project, clone it next to this repository:

```bash
git clone https://github.com/aliebrahiminiya01/glioma-grade-radiomics.git ../glioma-grade-radiomics
```

Follow the [radiomics setup instructions](https://github.com/aliebrahiminiya01/glioma-grade-radiomics#how-to-run)
to prepare `data/brats2020` and generate `data/features.csv`. The BraTS directory
must contain `name_mapping.csv`, `survival_info.csv` and one directory per patient
with the four MRI modalities and expert segmentation.

Return to the pipeline repository root and run:

```bash
RADIOMICS_DIR="$PWD/../glioma-grade-radiomics"
BRATS_DIR="$RADIOMICS_DIR/data/brats2020"
export GLIOMA_EXPERT_FEATURES="$RADIOMICS_DIR/data/features.csv"

.venv/bin/python src/prepare_slices.py --brats-dir "$BRATS_DIR" --out-dir data/nested/slices
.venv/bin/python src/run_nested.py --brats-dir "$BRATS_DIR"
.venv/bin/jupyter notebook notebooks/02_grade_and_survival.ipynb
```

If you cloned the radiomics repository elsewhere, set `RADIOMICS_DIR` to its absolute path.
Use the same arguments to resume a run. Completed checkpoints, masks and feature tables
are reused within that run. Use a new `--run-dir` when changing the dataset or training
configuration and export that absolute path as `GLIOMA_RUN_DIR` before starting Jupyter.
Raw data and run artifacts are local and excluded from Git.

The standalone `01_segmentation.ipynb` reads the original one-mask-per-patient layout.
Use the nested run artifacts for grading and survival.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
