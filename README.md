# 271SLDS
Skin Lesion Dataset Shift

## Data
The datasets are not included in the repo. Downloard them from the original sources:
 - HAM10000: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
 - BCN20000: https://api.isic-archive.com/collections/249/

## Setup:
1. Install dependencies
```
python -m pip install -r requirements.txt
```
For GPU training, install PyTorch from https://pytorch.org first.
CPU only training works, but is very slow for ResNet50.

## Run baseline:
- For Windows PoweShell:
```
python experiments\baseline_cross_dataset.py --ham_csv datasets\HAM10000\HAM10000_metadata --ham_dirs datasets\HAM10000\HAM10000_images_part_1 datasets\HAM10000\HAM10000_images_part_2 --bcn_gt datasets\BCN20000\BCN20000_gt.csv --bcn_meta datasets\BCN20000\BCN20000_metadata.csv --bcn_dir datasets\BCN20000\images --workers 0 --seeds 0 --out results\baseline\seed0_baseline_results.csv
```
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

The notebook in notebook/ contains the Kaggle version of these steps.
Each run writes:
   - <out>.csv: per evaluation metrics for the specific seed
   - <out>_summary.csv: grouped summary (std is NaN for a single seed; use the combined tables instead)
   - <out>_config.json: arguments, dataset sizes, hardware, and library versions