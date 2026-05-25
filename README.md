# MEA Project

Multi-directional Efficiency Analysis (MEA) comparing four variants:

- **Linear MEA** (CRS and VRS)
- **Non-linear MEA** with sigmoid frontier (CRS and VRS)
- **DL-Enhanced MEA** with deep learning frontier (CRS and VRS)
- **AMNN MEA** — Advanced Monotonic Neural Network scorer

## Requirements

Install dependencies:
## Data

Place your Excel data files in the `data/` folder.
Place AMNN model weights in `data/ML_MEA_saved_models/`.

## Configuration

Edit `config/config.yaml` to set file paths, column names,
and which variants to run.

## Run
Results are saved to `results/mea_results.yaml` and `results/mea_results.xlsx`.
