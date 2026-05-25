# MEA Variants for Port Equipment Efficiency Analysis

A complete research framework implementing and comparing **four variants of Multi-directional Efficiency Analysis (MEA)** applied to port equipment (gantry cranes and rubber-tyred gantries). The framework evaluates operational efficiency across multiple years using linear, non-linear, deep learning, and neural network approaches.

---

## 📌 What is MEA?

**Multi-directional Efficiency Analysis (MEA)** is a frontier-based efficiency measurement method that extends classical Data Envelopment Analysis (DEA). Unlike DEA, which projects all inputs and outputs simultaneously, MEA measures the maximum possible improvement in **each input and output direction independently**, then aggregates these into a comprehensive efficiency score.

For each Decision Making Unit (DMU — in this case a piece of port equipment), MEA produces:

- **Individual efficiency scores** — one per input and output variable
- **Comprehensive efficiency score** — a single aggregated score in [0, 1]

A score of **1.0** means the DMU is fully efficient. A score of **0.7** means it is operating at 70% of its frontier potential.

---

## 🏗️ Problem Setting

### Data
- **DMUs:** Monthly equipment records for port gantry cranes and rubber-tyred gantries
- **Years covered:** 2021, 2022, 2023, 2024
- **Inputs (to minimise):**
  - `Operation_duration_hr` — total operating hours
  - `Energy_consumption_KWh` — total energy consumed
- **Desirable output (to maximise):**
  - `Quantidade_Kg` — total cargo handled (kg)
- **Undesirable output (to minimise):**
  - `CO2_emission_kg` — total CO₂ emissions

### Research Question
> *Can non-linear and data-driven frontier estimation methods provide meaningfully different — and potentially more accurate — efficiency scores than classical linear MEA, and can neural networks learn to predict these scores directly without solving optimisation problems?*

---

## 🔬 Four MEA Variants Implemented

### 1. Linear MEA (Baseline)
The classical formulation. The production frontier is estimated by **linear programming (LP)**. Each sub-problem (input minimisation, output maximisation, undesirable output minimisation) is solved as a separate LP.

- **CRS version** — Constant Returns to Scale (no convexity constraint on λ)
- **VRS version** — Variable Returns to Scale (adds `Σλ = 1` convexity constraint)
- Solver: `scipy.optimize.linprog` with HiGHS backend

### 2. Non-linear MEA (Sigmoid Frontier)
The production frontier is **not assumed to be linear**. Instead, a **sigmoid function** is fitted to the normalised data each year, capturing the S-shaped non-linearity between inputs and desirable outputs:

```
f*(x) = L / (1 + exp(-k(x - x₀)))
```

The fitted sigmoid replaces the linear frontier in all MEA constraints. The sigmoid parameters `(L, k, x₀)` are re-estimated **fresh for every year** from that year's data.

- **CRS version** — no convexity constraint
- **VRS version** — adds `Σλ = 1`
- Solver: `scipy.optimize.minimize` with SLSQP

### 3. DL-Enhanced MEA (Deep Learning Frontier)
Instead of a hand-crafted sigmoid, a **deep neural network (TensorFlow/Keras)** learns the frontier mapping from inputs to desirable outputs. The key design decision:

> The DL model is trained once per year, then its predictions are **pre-evaluated at every DMU's actual input point** to produce a lookup table `f*(xⱼ)`. These scalar values enter the MEA constraints as fixed constants, keeping all sub-problems **linear in λ** — guaranteeing LP convergence.

- Architecture: `[128 → 256 → 64 → 1]` with LeakyReLU activations
- Custom loss: MSE + penalty for negative predictions
- **CRS version** — `linprog` (HiGHS)
- **VRS version** — `linprog` + convexity constraint

### 4. AMNN MEA (Advanced Monotonic Neural Network)
The most radical departure: the **entire MEA framework is replaced** by a trained neural network that directly predicts efficiency scores from raw DMU features. No optimisation is solved at inference time.

The network was trained (separately, in prior research) on MEA-computed labels using:
- **Monotonicity constraints** — efficiency must decrease as inputs increase, increase as desirable outputs increase
- **Consistency loss** — enforces quasi-concavity of the efficiency surface
- **Curriculum learning** — gradually increases monotonicity penalty during training

At inference, **6 candidate models** are evaluated per year:
- 5 individual fold models (from nested cross-validation)
- 1 ensemble of all 5 folds (averaged predictions)
- 1 final model trained on the full dataset

The candidate with the **lowest MAE against NonLinear MEA CRS scores** is automatically selected.

---

## 📁 Project Structure

```
MEA_Project/
│
├── config/
│   └── config.yaml              ← controls everything: data paths, columns, variants
│
├── src/
│   ├── data_loader.py           ← loads Excel, aggregates per DMU, normalises
│   ├── linear_mea.py            ← MEACRS + MEAVRS classes
│   ├── nonlinear_mea.py         ← NMEACRS + NMEAVRS + sigmoid fitting
│   ├── dl_mea.py                ← DLMEACRS + DLMEAVRS + DL frontier training
│   └── amnn_mea.py              ← AMNNScorer + model loading + best-of-N selection
│
├── data/
│   ├── df2_2021_porticos_gruas.xlsx   ← (not tracked by git — too large)
│   ├── df2_2022_porticos_gruas.xlsx
│   ├── df2_2023_porticos_gruas.xlsx
│   ├── df2_2024_porticos_gruas.xlsx
│   └── ML_MEA_saved_models/
│       ├── neural_network_fold_0.pth  ← (not tracked by git)
│       ├── neural_network_fold_1.pth
│       ├── neural_network_fold_2.pth
│       ├── neural_network_fold_3.pth
│       ├── neural_network_fold_4.pth
│       └── final_neural_network_model.pth
│
├── results/                     ← generated on each run (not tracked by git)
│   ├── mea_results.yaml
│   ├── mea_results.xlsx
│   └── plots/
│
├── main.py                      ← single entry point — runs everything
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Configuration

All settings are controlled by `config/config.yaml`. To apply this framework to a **new dataset**, only this file needs to be changed — no Python code modifications required.

```yaml
data:
  base_path: "data"
  files:
    2021: "df2_2021_porticos_gruas.xlsx"
    ...
  columns:
    dmu_id: "Monthly_Equipments"
    inputs:
      - "Operation_duration_hr"
      - "Energy_consumption_KWh"
    desirable_outputs:
      - "Quantidade_Kg"
    undesirable_outputs:
      - "CO2_emission_kg"
  aggregation: "sum"
  normalize: true

variants:
  linear_mea:
    enabled: true
  nonlinear_mea:
    enabled: true
  dl_mea:
    enabled: true
  amnn:
    enabled: true
    model_dir: "data/ML_MEA_saved_models"
```

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place data files

Put your Excel files in `data/` and AMNN model weights in `data/ML_MEA_saved_models/`.

### 3. Run

```bash
python main.py
```

A single command processes all years and all variants. Results are written automatically.

---

## 📊 Output

### `results/mea_results.yaml`
Full nested results structure per year → per DMU → per variant:

```yaml
2022:
  cpu_time_seconds:
    LinearCRS: 1.34
    NonLinearCRS: 87.2
    DLCRS: 11.9
    AMNN: 0.03
  DMUs:
    QC03_Jan:
      linear_MEA:
        CRS:
          comprehensive_efficiency: 0.812
          input_efficiency:
            Operation_duration_hr: 0.913
            Energy_consumption_KWh: 0.784
          output_efficiency:
            Quantidade_Kg: 0.881
          undesirable_output_efficiency:
            CO2_emission_kg: 0.763
        VRS:
          ...
      nonlinear_MEA: ...
      dl_MEA: ...
      amnn_MEA:
        selected_model: fold_3
        comprehensive_efficiency: 0.801
        abs_error_vs_nonlinear_crs: 0.011
```

### `results/mea_results.xlsx`
Flat table with one row per DMU per year, all variant scores side by side — ready for analysis in Excel or Python. Includes a separate sheet per year plus a combined `All_Results` sheet.

### `results/plots/`
Bar charts of comprehensive efficiency scores saved automatically per variant per year — no interactive windows, no blocking.

---

## ⏱️ Computational Cost Comparison

| Variant | Solver | Typical time (130 DMUs) |
|---|---|---|
| Linear MEA CRS | `linprog` HiGHS | ~1–2 s |
| Linear MEA VRS | `linprog` HiGHS | ~1–2 s |
| Non-linear MEA CRS | SLSQP | ~90–220 s |
| Non-linear MEA VRS | SLSQP | ~120–240 s |
| DL-Enhanced MEA CRS | `linprog` HiGHS | ~10–15 s |
| DL-Enhanced MEA VRS | `linprog` HiGHS | ~15–25 s |
| AMNN MEA | Forward pass only | **< 0.1 s** |

AMNN achieves a **~1000× speedup** over Non-linear MEA while producing scores validated against it.

---

## 🔑 Key Design Decisions

| Decision | Reason |
|---|---|
| Max-normalisation before all variants | Ensures all data is in [0,1] — required for sigmoid and DL training to operate in the same space as MEA constraints |
| Sigmoid re-fitted per year | Production patterns change year to year — a single global sigmoid would be misleading |
| DL frontier pre-evaluated as lookup table | Calling `model.predict()` inside SLSQP constraints creates a non-convex feasibility problem causing linesearch failures. Pre-evaluation keeps constraints linear |
| AMNN best-of-N selection per year | Different fold models may specialise differently — selecting the best per year rather than ensembling prevents averaging out individual strengths |
| VRS adds `Σλ = 1` everywhere | Translation invariance — the VRS frontier does not assume proportional scaling |

---

## 📦 Dependencies

Key packages used:

```
numpy, pandas, scipy
tensorflow / keras        ← DL frontier training
torch                     ← AMNN (PyTorch)
scikit-learn              ← RobustScaler, metrics
openpyxl                  ← Excel export
pyyaml                    ← config and results
matplotlib                ← plot saving
```

---

## 👤 Author

**Syed Kazmi**
Masters Research Project — Port Equipment Efficiency Analysis
University of Aveiro/ Department of Mathematics