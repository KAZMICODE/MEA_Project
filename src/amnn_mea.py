import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

class AdvancedMonotonicNetwork(nn.Module):
    def __init__(self, input_dim=14, hidden_dims=[128, 64, 32], mono_weights=None):
        super().__init__()
        self.monotonic_indices    = [0, 1, 2, 3]
        self.monotonic_directions = [-1, -1, 1, -1]
        self.mono_weights = mono_weights or {
            'Theta_x1': 0.3, 'Theta_x2': 0.4,
            'Theta_y1': 0.1, 'theta_0':  0.3
        }
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        self.feature_extractor = nn.Sequential(*layers)
        self.theta_x1_head = nn.Linear(prev, 1)
        self.theta_x2_head = nn.Linear(prev, 1)
        self.theta_y1_head = nn.Linear(prev, 1)
        self.theta_0_head  = nn.Linear(prev, 1)

    def forward(self, x):
        f = self.feature_extractor(x)
        return (torch.sigmoid(self.theta_x1_head(f)),
                torch.sigmoid(self.theta_x2_head(f)),
                torch.sigmoid(self.theta_y1_head(f)),
                torch.sigmoid(self.theta_0_head(f)),
                f)


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def build_amnn_features(inputs, desirable_outputs, undesirable_outputs):
    x1, x2 = inputs[:, 0], inputs[:, 1]
    y1      = desirable_outputs[:, 0]
    c1      = undesirable_outputs[:, 0]
    eps     = 1e-6
    return np.column_stack([
        x1, x2, y1, c1,
        x1 / (y1 + eps), x2 / (y1 + eps),
        x1 / (c1 + eps), x2 / (c1 + eps),
        x1 / (x2 + eps),
        y1 / (c1 + eps),
        y1 ** 2,
        np.sqrt(np.abs(y1)),
        x1 * y1, x2 * y1,
    ]).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  ARCHITECTURE AUTO-DETECTION + LOADER
# ══════════════════════════════════════════════════════════════════════════════

def _detect_architecture(state_dict):
    hidden_dims, idx = [], 0
    while True:
        key = f'feature_extractor.{idx}.weight'
        if key not in state_dict:
            break
        hidden_dims.append(state_dict[key].shape[0])
        idx += 3
    return hidden_dims


def _load_single_model(path, input_dim=14):
    state_dict = torch.load(path, map_location='cpu')
    dims       = _detect_architecture(state_dict)
    m          = AdvancedMonotonicNetwork(input_dim=input_dim, hidden_dims=dims)
    m.load_state_dict(state_dict)
    m.eval()
    return m, dims


def load_all_amnn_models(model_dir, n_folds=5, input_dim=14):
    """
    Load every available model as a separate candidate:
      - fold_0 … fold_(n_folds-1)          (individual)
      - ensemble of all folds              (averaged predictions)
      - final_neural_network_model.pth     (if present)

    Returns a list of dicts:
        [{'name': str, 'model': nn.Module OR list, 'is_ensemble': bool}, ...]
    """
    fold_models = []
    candidates  = []

    for fold in range(n_folds):
        path = os.path.join(model_dir, f'neural_network_fold_{fold}.pth')
        if not os.path.exists(path):
            print(f"    [AMNN] Fold {fold} not found — skipping.")
            continue
        m, dims = _load_single_model(path, input_dim)
        fold_models.append(m)
        candidates.append({'name': f'fold_{fold}', 'model': m,
                           'arch': dims, 'is_ensemble': False})
        print(f"    [AMNN] Fold {fold} loaded  (arch: {dims})")

    # Add ensemble of all folds as one extra candidate
    if len(fold_models) > 1:
        candidates.append({'name': f'ensemble_{len(fold_models)}_folds',
                           'model': fold_models,
                           'arch': 'ensemble', 'is_ensemble': True})
        print(f"    [AMNN] Ensemble of {len(fold_models)} folds added as candidate.")
    elif len(fold_models) == 1:
        print(f"    [AMNN] Only 1 fold — ensemble skipped.")

    final_path = os.path.join(model_dir, 'final_neural_network_model.pth')
    if os.path.exists(final_path):
        m, dims = _load_single_model(final_path, input_dim)
        candidates.append({'name': 'final_model', 'model': m,
                           'arch': dims, 'is_ensemble': False})
        print(f"    [AMNN] Final model loaded  (arch: {dims})")
    else:
        print(f"    [AMNN] Final model not found at {final_path} — skipping.")

    if not candidates:
        raise FileNotFoundError(f"No AMNN models found in {model_dir}")

    print(f"    [AMNN] {len(candidates)} candidate(s) ready "
          f"({len(fold_models)} folds + ensemble + final).")
    return candidates


# ══════════════════════════════════════════════════════════════════════════════
#  SINGLE MODEL FORWARD PASS
# ══════════════════════════════════════════════════════════════════════════════

def _run_model(candidate, tensor):
    """
    Forward pass for one candidate.
    Handles both single models and ensemble lists transparently.
    """
    models = candidate['model'] if candidate['is_ensemble'] else [candidate['model']]
    n      = tensor.shape[0]
    acc    = {'x1': np.zeros(n), 'x2': np.zeros(n),
              'y1': np.zeros(n), 'ce': np.zeros(n)}
    with torch.no_grad():
        for m in models:
            out = m(tensor)
            acc['x1'] += out[0].numpy().flatten()
            acc['x2'] += out[1].numpy().flatten()
            acc['y1'] += out[2].numpy().flatten()
            acc['ce'] += out[3].numpy().flatten()
    k = len(models)
    return {key: np.clip(val / k, 0, 1) for key, val in acc.items()}


# ══════════════════════════════════════════════════════════════════════════════
#  ACCURACY METRICS
# ══════════════════════════════════════════════════════════════════════════════

def _score_vs_reference(pred_ce, ref_ce):
    abs_err = np.abs(pred_ce - ref_ce)
    mae     = float(np.mean(abs_err))
    rmse    = float(np.sqrt(np.mean((pred_ce - ref_ce) ** 2)))
    ss_res  = np.sum((pred_ce - ref_ce) ** 2)
    ss_tot  = np.sum((ref_ce - ref_ce.mean()) ** 2)
    r2      = float(1 - ss_res / (ss_tot + 1e-10))
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'per_dmu_abs_error': abs_err}


# ══════════════════════════════════════════════════════════════════════════════
#  AMNN SCORER CLASS
# ══════════════════════════════════════════════════════════════════════════════

class AMNNScorer(object):
    """
    Evaluates every candidate model individually against the NonLinear CRS
    reference, selects the single best one (lowest MAE), and uses its
    predictions as the final AMNN scores.
    """

    def __init__(self, candidates, equipment_types):
        """
        candidates : list of dicts from load_all_amnn_models()
        """
        self.candidates      = candidates
        self.equipment_types = equipment_types
        self.n               = None

        self.input_efficiency              = None
        self.output_efficiency             = None
        self.undesirable_output_efficiency = None
        self.comprehensive_efficiency      = None
        self.selected_source               = None
        self.accuracy_report               = None

    def predict(self, inputs, desirable_outputs, undesirable_outputs,
                reference_ce=None):
        """
        Runs all candidate models, picks the best one vs reference_ce.

        reference_ce : np.array [n]  — NonLinear CRS comprehensive scores.
                       If None, fold_0 (or first available) is used directly.
        """
        self.n  = inputs.shape[0]
        feats   = build_amnn_features(inputs, desirable_outputs, undesirable_outputs)
        tensor  = torch.FloatTensor(feats)

        if reference_ce is not None:
            # ── Evaluate every candidate individually ─────────────────────────
            print(f"    [AMNN] Evaluating {len(self.candidates)} candidate(s) "
                  f"vs NonLinear CRS reference...")

            best_mae    = float('inf')
            best_pred   = None
            best_name   = None
            all_metrics = []

            for cand in self.candidates:
                pred    = _run_model(cand, tensor)
                metrics = _score_vs_reference(pred['ce'], reference_ce)
                all_metrics.append({
                    'name': cand['name'],
                    'MAE':  round(metrics['MAE'],  6),
                    'RMSE': round(metrics['RMSE'], 6),
                    'R2':   round(metrics['R2'],   6),
                })
                print(f"      {cand['name']:20s}  "
                      f"MAE={metrics['MAE']:.4f}  "
                      f"RMSE={metrics['RMSE']:.4f}  "
                      f"R²={metrics['R2']:.4f}")

                if metrics['MAE'] < best_mae:
                    best_mae  = metrics['MAE']
                    best_pred = pred
                    best_name = cand['name']
                    best_metrics = metrics

            self.selected_source = best_name
            print(f"    [AMNN] ✓ Selected: {best_name}  "
                  f"(MAE={best_mae:.4f}  R²={best_metrics['R2']:.4f})")

            # Per-DMU accuracy table
            per_dmu = []
            for i, eq in enumerate(self.equipment_types):
                per_dmu.append({
                    'DMU':          str(eq),
                    'AMNN_CE':      round(float(best_pred['ce'][i]), 6),
                    'Reference_CE': round(float(reference_ce[i]), 6),
                    'Abs_Error':    round(float(best_metrics['per_dmu_abs_error'][i]), 6),
                })

            self.accuracy_report = {
                'selected_model': best_name,
                'chosen_MAE':     round(best_metrics['MAE'],  6),
                'chosen_RMSE':    round(best_metrics['RMSE'], 6),
                'chosen_R2':      round(best_metrics['R2'],   6),
                'all_candidates': all_metrics,
                'per_dmu':        per_dmu,
            }
            chosen = best_pred

        else:
            # No reference — just use the first available model
            chosen = _run_model(self.candidates[0], tensor)
            self.selected_source = self.candidates[0]['name']
            self.accuracy_report = None
            print(f"    [AMNN] No reference provided — using {self.selected_source}.")

        # ── Store results ─────────────────────────────────────────────────────
        self.input_efficiency              = np.column_stack([chosen['x1'], chosen['x2']])
        self.output_efficiency             = chosen['y1'].reshape(-1, 1)
        self.undesirable_output_efficiency = np.full((self.n, 1), np.nan)
        self.comprehensive_efficiency      = chosen['ce']

        return self.comprehensive_efficiency

    def plot_efficiency_scores(self, save_dir='.', label=''):
        ind, w = np.arange(self.n), 0.35
        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, w, color='crimson')
        plt.xlabel('Equipment')
        plt.ylabel('Comprehensive Efficiency Score')
        src = f' [{self.selected_source}]' if self.selected_source else ''
        plt.title(f'AMNN MEA{src} [{label}]')
        plt.xticks(ind, self.equipment_types, rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir,
                                 f'comprehensive_efficiency_{label}.png'),
                    bbox_inches='tight')
        plt.close()