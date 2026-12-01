## Introduction

This document is a reproduction guide for "Transductive learning of the seascape reveals conservation blind spots for rare and threatened reef fishes" (publication link: to be added). The associated data and intermediate products are archived at [Zenodo](https://doi.org/10.5281/zenodo.24679887).

Intermediary files are provided in the archive so that users may reproduce selected steps without rebuilding every input. The workflow is not self-contained in this repository: raw survey data, raster inputs, the unlabelled prediction grid, trait tables, protected-area layers, and trained checkpoints must be obtained from the archive.

The commands below describe the intended order and identify places that need local configuration. The notebooks and YAML files contain absolute, machine-specific paths; replace them consistently before running.

## 1. Study design

The study uses 27,437 RLS/ATRC surveys from 103 geographic locations and 817 fish species after filtering species with fewer than 50 occurrences. Locations are assigned to spatial train, validation, and test subsets in a 60/20/20 split; surveys from one location remain in the same subset. The split in `RLS0` uses NumPy seed 248 and assigns each location by a uniform random draw: below 0.6 to train, 0.6-0.8 to validation, and 0.8 or above to test. This is an approximate percentage split, not an exact stratified allocation. Reuse the archived split for exact comparisons; changing the seed changes the held-out locations and results.

The predictors are four raster modalities generated from 20 socio-environmental variables:

| Modality | Channels | Nominal spatial extent and size |
| --- | ---: | --- |
| `env` | 15 | 100 km, 32 x 32 |
| `humhd` | 4 | 57 km, 128 x 128 |
| `bathy` | 1 | 57 km, 128 x 128 |
| `dhw` | 1 | 10 years of daily Degree Heating Week, reshaped from 10 x 365 and resized to 128 x 128 |

As described in the paper, each predictor is affine-scaled using its first and 99th percentiles to [0, 1], with values clipped to that interval. Preserve the archived rasters or the exact percentile values and transformation code; recomputing them with a different data scope can change the inputs.

The deep-learning comparison has three model families:

1. XGBoost models using summary statistics extracted from each raster.
2. Inductive deep models trained directly on labelled survey data without self-supervised pretraining.
3. Transductive deep models initialized with masked-autoencoder pretraining on labelled surveys plus 49,390 unlabelled points (4,939 coastal locations at 10 dates each).

The supervised tasks are presence/absence and biomass prediction for 817 species, plus three ecological indicators: species richness, threatened-species richness, and total biomass. The three indicators are log-transformed as described in the paper.

## 2. Repository and working directory

Run the Python scripts from the RLS directory so that the local `deep_utils.py` module and Hydra configuration directory are found:

```bash
cd /path/to/malpolon-marbec/examples/RLS
```

The package itself is in `../../malpolon` relative to this directory.

## 3. Environment

Use Linux and a CUDA-capable GPU for practical deep-learning training. Python 3.10 or 3.11 is recommended; the package metadata's Python >=3.7 declaration does not guarantee that current PyTorch, Lightning, TorchGeo, or geospatial releases support older interpreters. Install a mutually compatible `torch`, `torchvision`, and CUDA wheel set using the instructions for the target machine at [pytorch.org](https://pytorch.org/get-started/locally/).

From the repository root:

```bash
cd /path/to/malpolon-marbec
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./malpolon
python -m pip install -r examples/RLS/requirements.txt
```

Install R and the packages used by the Boyce scripts and transferability
analysis:

```r
install.packages(c("readr", "dplyr", "stringr", "purrr", "progress", "modEvA", "FNN", "FSA"))
```

The SLURM launch scripts are examples for one cluster, not portable environment setup. They activate a hard-coded virtual environment and contain job dependencies that must be replaced.

## 4. Configure the data root

The checked-in YAML files use:

```text
/marbec-data/RLS-Australia/malpolon/
```

Either mount the archive at that path or override `data.root` on every Hydra command. The expected layout includes:

```text
<data-root>/
  inputs/australia/
    database_common.csv
    database_common_trainval.csv
    database_transductif.csv
    database_common_metadata.csv
    site_metadata.csv
    biomass_lognorm.csv
    biomass_lognorm_trainval.csv
    biomass_lognorm_maxima.csv
    eco_indic_maxima.csv
    env/<survey_id>.npy
    humhd/<survey_id>.npy
    bathy/<survey_id>.npy
    dhw/<survey_id>.npy
  inputs/australiapreds/
    auspredgrid.csv
    auspredgrid_eco.csv
    env/<survey_id>.npy
    humhd/<survey_id>.npy
    bathy/<survey_id>.npy
    dhw/<survey_id>.npy
  outputs/
    <checkpoint_name>
      Seed<1-5>
        last.ckpt
  logs/
```

`RLSDataModule` loads each `.npy` raster by survey ID, transposes arrays from height x width x channels to channels x height x width, center-crops `humhd` and `bathy` to 128 pixels, and resizes `dhw` to 128 pixels. Directory names and channel counts must match the modality names and model configuration. Before full runs, load a sample survey ID from every modality and verify shape, dtype, finite values, and alignment with its CSV row.

## 5. Prepare the datasets with RLS0

Open `RLS0 - Data preparation.ipynb` in Jupyter or VS Code and run its cells in order. Update the raw-data, GeoEnrich, and output paths first. The raw survey cells expect the RLS/ATRC CSV exports used in the paper; the notebook currently names local files under `/data/data/RLS/AODN 2024-09-17/`.

The notebook's intended operations include:

1. Read RLS/ATRC survey metadata and fish biomass, pivot species observations by `survey_id`, and remove incomplete records.
2. Assign train, validation, and test subsets by location using seed 248.
3. Filter to the 817 common species (occurrence count greater than 50) and create the transformed biomass table.
4. Create site metadata and distance-to-training diagnostics
5. Create point map for Figure 8a.
6. (Optional) Calculate PCA of the environmental space.
7. (Optional) Download satellite imagery through STAC and Planetary Computer.


The biomass preparation cells apply `log(1 + biomass)` and divide each species column by its maximum. Preserve the per-species maxima needed to convert normalized predictions back to biomass units.

### Input diagnostics with RLS1

`RLS1 - Plot inputs.ipynb` creates predictor-cube visualizations and exploratory
distance (Figure S5), distinctiveness, PCA, and assemblage analyses.


## 6. Train and run deep models

Four configuration files are provided in the config subfolder:

- `config/rls_aus_fm.yaml` — Foundation-model configuration for masked reconstruction across the four raster modalities. It uses 50% masking with 8 × 8 patches and is intended for pretraining, not supervised prediction.
- `config/rls_aus_binned_pa.yaml` — Presence/absence prediction configuration for the 817 species on `auspredgrid.csv`, with two output classes per species. It points to a checkpoint for grid inference.
- `config/rls_aus_reg.yaml` — Biomass regression configuration for 817 species using `biomass_lognorm.csv`. It is set up without pretrained branch checkpoints; set the seed and run options for the intended experiment.
- `config/rls_aus_reg_eco.yaml` — Ecological-indicator prediction configuration for three targets on `auspredgrid_eco.csv`. It points to dated checkpoints and is not configured for labelled-data training.


The same config file is used for training in inference. Set `run.inference` accordingly (NB: in older config files, `run.predict` is used; you need to replace it with `run.inference`), and provide a checkpoint in `run.checkpoint_path`. For testing purposes, use `run.testing: true` in addition to `run.predict: true` to produce all relevant metrics.

The paper repeats each model five times with different seeds. Use seeds 1-5 for every compared model family and task using hydra multirun, e.g.
```bash
python rls_aus_binned.py -cn "rls_aus_binned_pa" -m run.seed=1,2,3,4,5
```

**You may use the provided checkpoints to run inference directly (both for tests and predictions).**
They are named after the experiment: td = transductive, inf = inductive, pa = presence-absence, reg = biomass, eco = ecological indicators.

If you want to replicate training the models, look at the configuration files provided in the archive.
For an inductive model, use no foundation checkpoint and the same architecture as the transductive model; for a transductive model, load the foundation checkpoints using `model.submodels.<modality>.checkpoint`.

### Pretrain the transductive foundation model

`rls_aus_binned.py` runs masked reconstruction when `data.mask_inputs > 0`. The foundation configuration is `config/rls_aus_fm.yaml`. Run from the RLS directory:

The foundation model has four ResNet-18 branches and reconstructs randomly masked spatial patches with mean squared error. The current config uses `mask_inputs: 0.5`, `mae_patch_size: 8`, and `max_epochs: 5`, matching the paper's 50% masking of 8 x 8 tiles. Keep the four modality inputs, patch size, masking ratio, optimizer, epoch count, and any ImageNet initialization fixed and record them. Save `last.ckpt`, the resolved Hydra config, logs, and the exact code revision for each run.


### Presence/absence

`rls_aus_binned.py` runs classification when `data.mask_inputs <= 0`. The available `config/rls_aus_binned_pa.yaml` is configured for inference on `auspredgrid.csv`, with two classes for each of 817 species. For training and testing, use `data.dataset_name: database_common.csv`.

For PA prediction-grid inference (`run.testing=false`), `rls_aus_binned.py` reads a `testF1*.csv` from the checkpoint's parent directory to recover the threshold. Either reproduce it by running the testing phase first or get it from the `output_predictions.zip` archive's corresponding checkpoint subfolder.


### Biomass regression

Use `rls_aus_reg.py` for regression tasks. The provided `config/rls_aus_reg.yaml` is configured to train from `biomass_lognorm.csv` with `run.inference=false`. Use `data.dataset_name: auspredgrid.csv` for predictions.

If biomass predictions are filtered by PA, provide the matching validation-derived PA predictions through `run.pa_predictions_path`; otherwise leave this filtering disabled consistently across models.


### Ecological indicators

Use `rls_aus_reg.py` for regression tasks. `config/rls_aus_reg_eco.yaml` predicts three indicators on `auspredgrid_eco.csv`; use `data.dataset_name: eco_indic_norm.csv` for training and testing.

### Metrics

When testing, metrics are automatically produced using the held-out location-level test set and saved to the specified output folder. For PA, a threshold is selected on validation data by matching mean predicted species richness to observed validation richness. The scripts export files such as:

```text
predictions-probs.csv
predictions-probs-trainval.csv
predictions-biomass.csv
predictions-biomass-trainval.csv
presences--TH=<threshold>.csv
```

The helper functions in `results_utils.py` aggregate the five seeds and report normal-approximation 95% confidence intervals as `mean +/- 1.96 * SEM`. Use the same metric definitions and threshold procedure for XGBoost, inductive, and transductive models.


## 7. Train the XGBoost baselines with RLS2

Run `RLS2 - Baselines.ipynb` after the prepared tables and rasters exist. Set the notebook's `root`, `inputs_path`, and output paths to the local data root. The notebook:

1. Extracts mean, standard deviation, and center-value features from raster modalities.
2. Extracts mean, standard deviation, and maximum-over-time features for DHW.
3. Trains separate XGBoost models for species PA, biomass, and ecological indicators.
4. Sweeps the subset/subsampling value from 0.1 through 0.9.
5. Selects the best value independently per species and task using validation scores.
6. Writes predictions and validation summaries below the `xgb/` directory.

Keep the location split, input features, class/target transforms, XGBoost parameters, validation selection procedure, and random seeds aligned with the deep-model comparison. Retain the selected subset value per species/task and the validation results; do not select hyperparameters using test metrics. The notebook contains legacy/unused Random Forest and binned-model cells, which are not part of the described baseline.

## 8. Explore outputs with RLS3

The notebook:

1. Visualizes groundtruth vs predicted Species Richness
2. Loads embeddings to explore their structure and correlations to environment (Figures 7, S3 and S4)
3. Calculates groundtruth ecological indicators.
4. Calculates metrics for "assembled" ecological indicators provided in the paper.
5. Calculates calibration values for ecological indicators, using the validation dataset.


## 9. Calculate Boyce scores

The R scripts expect prediction CSVs and dated output directories to already exist. Edit their hard-coded `root`, `inputs_path`, `output_path`, and `pred_dir` values first.

For XGBoost predictions:

```bash
Rscript Boyce.R
```

For deep PA predictions:

```bash
Rscript Boyce_deep.R
```

Both scripts read the 817-species ground truth and write `boyce.csv` per seed.

## 10. Compare models with RLS4

Run `RLS4 - Model comparison.ipynb` after RLS2 and the Boyce scripts have completed. Configure paths to the XGBoost, inductive, and transductive output trees, then execute the notebook in order. It combines five-seed metrics and produces the reported comparisons, including:

- species-ranked performance and performance changes (Figures 2a, 2b, 3, S1a, S1b);
- biomass regression performance (Figure S2)
- rare-species, prevalence, and threatened-species analyses (Figures 2c, 2d, S1c, Tables S1, S2);
- Ecological-indicator comparison (Figure 6);

The rarity and threat analyses require external tables including `/data/data/RLS/traits.csv`, `/data/data/RLS/especes_menacees_edgar.csv`, and `/data/data/RLS/Boyce_etal_2022_NATCC.csv`. Obtain the exact archived versions, update notebook paths, and preserve species-name joins and missing-value handling.

### Transferability analysis

`Transferability Check.R` compares transductive-minus-inductive Boyce scores across near/mid/far test-location groups using XGBoost compound features and five-seed predictions. It depends on the exact output run names and the files `database_common.csv` and `xgb/X_compound_values_mm.csv`; update those paths
before use. This is an additional analysis, not a prerequisite for the core model comparison.

## 11. Produce maps with RLS5

Run `RLS5 - Australia maps.ipynb` after prediction-grid inference has been performed for all five seeds. The notebook joins predictions to latitude, longitude, depth, and date metadata, then uses the helpers in `results_utils.py` to calculate seed means and confidence intervals.

The mapping helpers:

- `export_map()` writes two-band GeoTIFFs containing the mean and confidence interval;
- `convert_to_png()` renders prediction maps and uncertainty markers;
- `blindspots_map()` overlays threatened-species richness and highly protected areas.

Update hard-coded paths to the ocean raster and protected-area layer, for example:

```text
/home/gaetan/Downloads/oceans50m.tiff
/home/gaetan/Downloads/aus_highly_protected.gpkg
```

The notebook also writes map products under paths such as `/home/gaetan/maps/log_sr/`, `/home/gaetan/maps/log_uicn_sr/`, and `/home/gaetan/maps/<species>/`. Replace these with a writable local output directory. Record the source/version, coordinate reference system, geometry, buffering, and resolution of external layers; the protected-area overlap result depends on these choices. Retain the intermediate GeoTIFFs, not only rendered PNGs.