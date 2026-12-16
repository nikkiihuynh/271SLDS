# 271SLDS
Skin Lesion Dataset Shift: Robustness of Skin Lesion Classifiers to Dataset Shift: Identifying and Mitigating Cross-Dataset Performance Degradation on HAM10000 and BCN20000


## Research Questions
1. To what extent does the classification performance of deep learning models trained on HAM10000 degrade when evaluated on BCN20000, and vice versa?

2. What differences in image characteristics, feature distributions, and diagnostic class distributions between HAM10000 and BCN20000 are associated with cross-dataset performance degradation?

3. To what extent can robust data augmentation and domain generalization techniques reduce cross-dataset performance degradation in deep learning-based skin lesion classification?
## Data
The datasets are not included in the repo. Download them from the original sources:
 - HAM10000: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
 - BCN20000: https://api.isic-archive.com/collections/249/

The datasets/ folder should contain:
  1. HAM10000
      - HAM10000_images_part_1
      - HAM10000_images_part_2
      - HAM10000_metadata
  2. BCN20000
      - images/
      - BCN_metadata.csv
      - BCN20000_gt (the groundtruth file)

## Setup:
1. Install dependencies
```
python -m pip install -r requirements.txt
```
For GPU training, install PyTorch from https://pytorch.org first.
CPU only training works, but is very slow for ResNet50.

## Reproducing the Results
Replace <HAM> and <BCN> with your dataset folders.

### 1. Baseline
- For Windows PowerShell:
```
python experiments\baseline_cross_dataset.py --ham_csv datasets\HAM10000\HAM10000_metadata --ham_dirs datasets\HAM10000\HAM10000_images_part_1 datasets\HAM10000\HAM10000_images_part_2 --bcn_gt datasets\BCN20000\BCN20000_gt.csv --bcn_meta datasets\BCN20000\BCN20000_metadata.csv --bcn_dir datasets\BCN20000\images --workers 0 --seeds 0 --out results\baseline\seed0_baseline_results.csv
```
NOTE: Must repeat with --seeds 1 and --seeds 2 (and matching out names) for three-seed results.
- For Linux / Kaggle / Colab:
```
python experiments/baseline_cross_dataset.py \
  --ham_csv <HAM>/HAM10000_metadata \
  --ham_dirs <HAM>/HAM10000_images_part_1 <HAM>/HAM10000_images_part_2 \
  --bcn_gt <BCN>/BCN20000_gt.csv \
  --bcn_meta <BCN>/BCN20000_metadata.csv \
  --bcn_dir <BCN>/images \
  --workers 2 --seeds 0 \
  --out results/baseline/seed0_baseline_results.csv
```
NOTE: Must repeat with --seeds 1 and --seeds 2 (and matching out names) for three-seed results.

Defaults: ResNet50, Adam, learning rate 1e-4, batch size 32, up to 20 epochs with early stopping (patience 5). 

To run a simple test, use --epochs 1 --seeds 0.

The notebook in notebooks/ contains the Kaggle version of these steps.
Each run writes:
   - <out>.csv: per evaluation metrics for the specific seed
   - <out>_summary.csv: grouped summary (std is NaN for a single seed; use the combined tables instead)
   - <out>_config.json: arguments, dataset sizes, hardware, and library versions

### 2. Augmentation and LDDG experiments
run_experiment.py imports the baseline so that the data, split, seeds, training, and metrics are identical. For the experiments, only one feature is changed per method. Both scripts should be kept in experiments/. 
```
python experiments/run_experiment.py \
  --method aug_photometric --seeds 0 1 2 \
  --ham_csv <HAM>/HAM10000_metadata \
  --ham_dirs <HAM>/HAM10000_images_part_1 <HAM>/HAM10000_images_part_2 \
  --bcn_gt <BCN>/BCN20000_gt.csv --bcn_meta <BCN>/BCN20000_metadata.csv --bcn_dir <BCN>/images \
  --workers 2 --out results/aug_photometric/aug_photometric_results.csv
```
NOTE: Must repeat with the methods aug_mix and lddg.
For LDDG, the weights default to --lambda rank 0.001 --lambda_kl 0.4. 
Each method took roughly about 3 to 4 GPU hours for three seeds on a T4.
The LDDG weight comparison is in notebooks/run_lddg_tuning_kaggle.ipynb and its outputs are in tuning/. 

### 3. Dataset Difference Analysis
```
python analysis/dataset_shift.py \
  --ham_csv <HAM>/HAM10000_metadata \
  --ham_dirs <HAM>/HAM10000_images_part_1 <HAM>/HAM10000_images_part_2 \
  --bcn_gt <BCN>/BCN20000_gt.csv --bcn_meta <BCN>/BCN20000_metadata.csv --bcn_dir <BCN>/images \
  --workers 2 --outdir results/rq2
```
The image characteristics and embeddings are cached in results/rq2/ to allow faster reruns. This outputs the class distribution table and plot, image statistics summary and histograms, t-SNE plot, and the dataset classifier AUC table.

### 4. Grouped Results
```
python analysis/aggregate_results.py --results results --out results/summary
```
grouped_results.py outputs the mean ± std tables, the in-distribution and cross-dataset degradation difference, and paired differences from the baseline. 

## Output Files
Each experiment run writes:
  - <out>.csv: per evaluation metrics for each seed
  - <out>_summary.csv: for the baseline script only, it outputs the grouped summary. std is NaN for a single seed, therefore look at results/summary/ instead
  - <out>_config.json: outputs the arguments, dataset sizes, hardware, and library versions used during the run
  