import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.optimize import minimize

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow.keras.backend as K

# Suppress Keras deprecation warnings that clutter output
warnings.filterwarnings('ignore', category=UserWarning, module='keras')


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — Train DL frontier model for one year
# ══════════════════════════════════════════════════════════════════════════════

def _positive_mse(y_true, y_pred):
    mse     = K.mean(K.square(y_true - y_pred))
    penalty = 0.2 * K.mean(K.relu(-y_pred) ** 2)
    return mse + penalty


def _build_model(input_dim, dl_cfg):
    hidden  = dl_cfg.get('hidden_layers', [128, 256, 64])
    lr      = dl_cfg.get('learning_rate', 0.001)
    decay   = dl_cfg.get('decay_rate', 0.95)
    decay_s = dl_cfg.get('decay_steps', 1000)

    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr, decay_steps=decay_s, decay_rate=decay)

    model_layers = []
    for idx, units in enumerate(hidden):
        kwargs = {'input_shape': (input_dim,)} if idx == 0 else {}
        model_layers.append(
            layers.Dense(units,
                         activation=keras.layers.LeakyReLU(alpha=0.01),
                         **kwargs))
    model_layers.append(layers.Dense(1))

    model = keras.Sequential(model_layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
                  loss=_positive_mse)
    return model


def train_dl_frontier(inputs, desirable_outputs, dl_cfg):
    """
    Train one DL model per desirable output on this year's data.

    inputs / desirable_outputs are ALREADY max-normalized to [0,1] by
    data_loader — no further scaling is applied here, so the learned
    function operates entirely in the same [0,1] space as the MEA
    constraints. This avoids any scaling mismatch during optimization.

    Returns
    -------
    learned_functions : dict {r: callable(x_1d) -> float}
        Pure-numpy forward pass — no TF overhead inside SLSQP.
    """
    epochs     = dl_cfg.get('epochs', 200)
    batch_size = dl_cfg.get('batch_size', 16)
    r_count    = desirable_outputs.shape[1]
    m          = inputs.shape[1]

    learned_functions = {}

    for r in range(r_count):
        y = desirable_outputs[:, r].astype(np.float32)

        model = _build_model(input_dim=m, dl_cfg=dl_cfg)
        print(f"    Training DL frontier model for output {r}  "
              f"(epochs={epochs}, batch={batch_size})...")
        model.fit(inputs.astype(np.float32), y,
                  epochs=epochs, batch_size=batch_size, verbose=0)
        print(f"    Model {r} trained. "
              f"Train predictions range: "
              f"[{model.predict(inputs.astype(np.float32), verbose=0).min():.4f}, "
              f"{model.predict(inputs.astype(np.float32), verbose=0).max():.4f}]")

        # ── Pure-numpy forward pass (no TF during SLSQP) ──────────────────────
        weights = [w.numpy() for w in model.weights]
        alpha   = 0.01   # LeakyReLU alpha

        # Pre-compute output range on training data for clipping
        train_preds = model.predict(inputs.astype(np.float32), verbose=0).flatten()
        pred_min = float(train_preds.min())
        pred_max = float(train_preds.max())

        def make_numpy_fn(ws, al, p_min, p_max):
            pairs        = [(ws[i], ws[i+1]) for i in range(0, len(ws)-2, 2)]
            W_out, b_out = ws[-2], ws[-1]
            def leaky(x): return np.where(x >= 0, x, al * x)
            def predict_np(x_raw_1d):
                # Clip input to [0,1] — weighted sums can drift slightly outside
                x_in = np.clip(x_raw_1d, 0.0, 1.0)
                h    = np.array(x_in, dtype=np.float32).reshape(1, -1)
                for W, b in pairs:
                    h = leaky(h @ W + b)
                raw = float((h @ W_out + b_out)[0, 0])
                # Clip output to training range — prevents infeasible constraints
                # from out-of-distribution inputs during optimization
                return float(np.clip(raw, max(0.0, p_min), p_max))
            return predict_np

        learned_functions[r] = make_numpy_fn(weights, alpha, pred_min, pred_max)

        print(f"    Output {r} prediction range on training data: "
              f"[{pred_min:.4f}, {pred_max:.4f}]")

    return learned_functions, None, None   # scalers no longer used


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED: compute weighted-input vector from lambda array
# ══════════════════════════════════════════════════════════════════════════════

def _weighted_inputs(lambdas, inputs_matrix):
    """Σ λ_j x_j  → shape (m,)"""
    return inputs_matrix.T @ lambdas


# ══════════════════════════════════════════════════════════════════════════════
#  DLMEACRS  —  DL-Enhanced MEA, Constant Returns to Scale
# ══════════════════════════════════════════════════════════════════════════════

class DLMEACRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,
                 equipment_types, learned_functions):
        self.inputs               = inputs
        self.desirable_outputs    = desirable_outputs
        self.undesirable_outputs  = undesirable_outputs
        self.equipment_types      = equipment_types
        self._lf                  = learned_functions
        # g is always identity for undesirable outputs
        self._g = {k: (lambda x: x) for k in range(undesirable_outputs.shape[1])}

        self.n = inputs.shape[0]
        self.m = inputs.shape[1]
        self.r = desirable_outputs.shape[1]
        self.s = undesirable_outputs.shape[1]

        self.unit_                         = range(self.n)
        self.input_efficiency              = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency             = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)
        self.comprehensive_efficiency      = np.zeros(self.n, dtype=float)
        self.inputs_min                    = np.zeros((self.n, self.m))
        self.outputs_max                   = np.zeros((self.n, self.r))
        self.undesirable_outputs_min       = np.zeros((self.n, self.s))
        self.beta_results                  = np.zeros((self.n, self.m + self.r + self.s))
        self.failed_operations_count       = 0

    # ── Input minimization ────────────────────────────────────────────────────
    def __input_minimization(self, unit, d_target):
        lf, g = self._lf, self._g
        def objective(x): return x[0]
        constraints = []
        # CRS: no sum(lambda)=1
        for i in range(self.m):
            if i == d_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: x[0] - np.dot(self.inputs[:, i], x[1:])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: self.inputs[unit, i] - np.dot(self.inputs[:, i], x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: (
                    lf[r](_weighted_inputs(x[1:], self.inputs))
                    - self.desirable_outputs[unit, r])})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: (
                    np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                    - self.undesirable_outputs[unit, k])})
        bounds = [(0, None)] + [(0, None)] * self.n
        result = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                          bounds=bounds, constraints=constraints,
                          options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [DLMEACRS] Input min failed: {self.equipment_types[unit]}, d={d_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if result.x is not None else self.inputs[unit, d_target]

    # ── Output maximization ───────────────────────────────────────────────────
    def __output_maximization(self, unit, r_target):
        lf, g = self._lf, self._g
        def objective(x): return -x[0]
        constraints = []
        for r in range(self.r):
            if r == r_target:
                # x[0] = delta_r0,  x[1:] = lambdas
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: (
                        lf[r](_weighted_inputs(x[1:], self.inputs)) - x[0])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: (
                        lf[r](_weighted_inputs(x[1:], self.inputs))
                        - self.desirable_outputs[unit, r])})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.dot(self.inputs[:, i], x[1:])})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: (
                    np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                    - self.undesirable_outputs[unit, k])})
        bounds = [(0, None)] + [(0, None)] * self.n
        # Warm-start: put all weight on the current unit — always feasible
        x0_init         = np.zeros(self.n + 1)
        x0_init[0]      = self.desirable_outputs[unit, r_target]
        x0_init[unit+1] = 1.0
        result  = minimize(objective, x0_init, method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [DLMEACRS] Output max failed: {self.equipment_types[unit]}, r={r_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if result.x is not None else np.max(self.desirable_outputs[:, r_target])

    # ── Undesirable output minimization ───────────────────────────────────────
    def __undesirable_output_minimization(self, unit, k_target):
        lf, g = self._lf, self._g
        def objective(x): return x[0]
        constraints = []
        for k in range(self.s):
            if k == k_target:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: (
                        np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                        - x[0])})
            else:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: (
                        np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                        - self.undesirable_outputs[unit, k])})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.dot(self.inputs[:, i], x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: (
                    lf[r](_weighted_inputs(x[1:], self.inputs))
                    - self.desirable_outputs[unit, r])})
        min_val = 0.15 * self.undesirable_outputs[unit, k_target]
        max_val = self.undesirable_outputs[unit, k_target]
        bounds  = [(min_val, max_val)] + [(0, None)] * self.n
        result  = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [DLMEACRS] Undesirable min failed: {self.equipment_types[unit]}, k={k_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if result.x is not None else self.undesirable_outputs[unit, k_target]

    # ── Multi-objective optimization ───────────────────────────────────────────
    def multi_objective_optimization(self):
        lf, g    = self._lf, self._g
        d_star   = self.inputs_min
        del_star = self.outputs_max
        phi_star = self.undesirable_outputs_min
        beta_res = np.zeros((self.n, self.m + self.r + self.s))

        for unit in range(self.n):
            c = np.concatenate(([0] * self.n, [-1] * (self.m + self.r + self.s)))
            def objective(x): return np.dot(c[self.n:], x[self.n:])
            constraints = []
            # CRS: no convexity constraint
            for i in range(self.m):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i, u=unit: (
                        -np.dot(self.inputs[:, i], x[:self.n])
                        + self.inputs[u, i]
                        - x[self.n + i] * (self.inputs[u, i] - d_star[u, i]))})
            for r in range(self.r):
                # f*(Σλx) >= y_r0 + β*(δ* - y_r0)
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r, u=unit: (
                        lf[r](_weighted_inputs(x[:self.n], self.inputs))
                        - self.desirable_outputs[u, r]
                        - x[self.n + self.m + r]
                        * (del_star[u, r] - self.desirable_outputs[u, r]))})
            for k in range(self.s):
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k, u=unit: (
                        np.dot(g[k](x[:self.n]) * self.undesirable_outputs[:, k], np.ones(self.n))
                        - self.undesirable_outputs[u, k]
                        + x[self.n + self.m + self.r + k]
                        * (self.undesirable_outputs[u, k] - phi_star[u, k]))})
            bounds = [(0, None)] * self.n + [(0, 0.999999)] * (self.m + self.r + self.s)
            result = minimize(objective,
                              np.zeros(self.n + self.m + self.r + self.s),
                              method='SLSQP', bounds=bounds, constraints=constraints,
                              options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
            if result.success:
                beta_res[unit] = result.x[self.n:]
        return beta_res

    # ── Efficiency calculations (same formula as all other variants) ──────────
    def calculate_input_efficiency(self, unit):
        x0      = self.inputs[unit]
        d_star  = self.inputs_min[unit]
        beta_i0 = self.beta_results[unit, :self.m]
        return np.clip((x0 - beta_i0 * (x0 - d_star)) / (x0 + 1e-10), 0, 1)

    def calculate_output_efficiency(self, unit):
        y0      = self.desirable_outputs[unit]
        delta   = self.outputs_max[unit]
        beta_r0 = self.beta_results[unit, self.m:self.m + self.r]
        return np.clip(y0 / (y0 + beta_r0 * (delta - y0 + 1e-10)), 0, 1)

    def calculate_undesirable_output_efficiency(self, unit):
        c0      = self.undesirable_outputs[unit]
        phi     = self.undesirable_outputs_min[unit]
        beta_k0 = self.beta_results[unit, self.m + self.r:]
        return np.clip((c0 - beta_k0 * (c0 - phi)) / (c0 + 1e-10), 0, 1)

    def calculate_comprehensive_efficiency(self):
        ce = np.zeros(self.n)
        for unit in range(self.n):
            bi  = self.beta_results[unit, :self.m]
            br  = self.beta_results[unit, self.m:self.m + self.r]
            bk  = self.beta_results[unit, self.m + self.r:]
            num = 1 - (1/self.m) * np.sum(
                bi * (self.inputs[unit] - self.inputs_min[unit]) / self.inputs[unit])
            den = 1 + (1/(self.r + self.s)) * (
                np.sum(br * (self.outputs_max[unit] - self.desirable_outputs[unit])
                       / self.desirable_outputs[unit]) +
                np.sum(bk * (self.undesirable_outputs[unit] - self.undesirable_outputs_min[unit])
                       / self.undesirable_outputs[unit]))
            ce[unit] = num / den
        self.comprehensive_efficiency = ce
        return ce

    def plot_efficiency_scores(self, save_dir='.', label=''):
        ind, width = np.arange(self.n), 0.35
        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, width, color='steelblue')
        plt.xlabel('Equipment'); plt.ylabel('Comprehensive Efficiency Score')
        plt.title(f'DL-Enhanced MEA (CRS) [{label}]')
        plt.xticks(ind, self.equipment_types, rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'comprehensive_efficiency_{label}.png'),
                    bbox_inches='tight')
        plt.close()

    def fit(self):
        eps = 1e-10
        self.inputs              = np.where(self.inputs <= 0, eps, self.inputs)
        self.desirable_outputs   = np.where(self.desirable_outputs <= 0, eps, self.desirable_outputs)
        self.undesirable_outputs = np.where(self.undesirable_outputs <= 0, eps, self.undesirable_outputs)
        self.inputs_min              = np.zeros((self.n, self.m))
        self.outputs_max             = np.zeros((self.n, self.r))
        self.undesirable_outputs_min = np.zeros((self.n, self.s))
        self.beta_results            = np.zeros((self.n, self.m + self.r + self.s))
        self.input_efficiency              = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency             = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)

        for unit in self.unit_:
            for i in range(self.m):
                self.inputs_min[unit, i] = self.__input_minimization(unit, i)
            for r in range(self.r):
                self.outputs_max[unit, r] = self.__output_maximization(unit, r)
            for k in range(self.s):
                self.undesirable_outputs_min[unit, k] = self.__undesirable_output_minimization(unit, k)

        self.beta_results = self.multi_objective_optimization()

        for unit in self.unit_:
            self.input_efficiency[unit]              = self.calculate_input_efficiency(unit)
            self.output_efficiency[unit]             = self.calculate_output_efficiency(unit)
            self.undesirable_output_efficiency[unit] = self.calculate_undesirable_output_efficiency(unit)

        self.comprehensive_efficiency = self.calculate_comprehensive_efficiency()
        print(f"    Failed operations: {self.failed_operations_count}")


# ══════════════════════════════════════════════════════════════════════════════
#  DLMEAVRS  —  DL-Enhanced MEA, Variable Returns to Scale
#  Identical to DLMEACRS but every sub-problem adds sum(lambda) = 1
# ══════════════════════════════════════════════════════════════════════════════

class DLMEAVRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,
                 equipment_types, learned_functions):
        self.inputs               = inputs
        self.desirable_outputs    = desirable_outputs
        self.undesirable_outputs  = undesirable_outputs
        self.equipment_types      = equipment_types
        self._lf                  = learned_functions
        self._g = {k: (lambda x: x) for k in range(undesirable_outputs.shape[1])}

        self.n = inputs.shape[0]
        self.m = inputs.shape[1]
        self.r = desirable_outputs.shape[1]
        self.s = undesirable_outputs.shape[1]

        self.unit_                         = range(self.n)
        self.input_efficiency              = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency             = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)
        self.comprehensive_efficiency      = np.zeros(self.n, dtype=float)
        self.inputs_min                    = np.zeros((self.n, self.m))
        self.outputs_max                   = np.zeros((self.n, self.r))
        self.undesirable_outputs_min       = np.zeros((self.n, self.s))
        self.beta_results                  = np.zeros((self.n, self.m + self.r + self.s))
        self.failed_operations_count       = 0

    def __input_minimization(self, unit, d_target):
        lf, g = self._lf, self._g
        def objective(x): return x[0]
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:]) - 1}]   # VRS
        for i in range(self.m):
            if i == d_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: x[0] - np.dot(self.inputs[:, i], x[1:])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: self.inputs[unit, i] - np.dot(self.inputs[:, i], x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: (
                    lf[r](_weighted_inputs(x[1:], self.inputs))
                    - self.desirable_outputs[unit, r])})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: (
                    np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                    - self.undesirable_outputs[unit, k])})
        bounds = [(0, None)] + [(0, None)] * self.n
        result = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                          bounds=bounds, constraints=constraints,
                          options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [DLMEAVRS] Input min failed: {self.equipment_types[unit]}, d={d_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if result.x is not None else self.inputs[unit, d_target]

    def __output_maximization(self, unit, r_target):
        lf, g = self._lf, self._g
        def objective(x): return -x[0]
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:]) - 1}]   # VRS
        for r in range(self.r):
            if r == r_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: (
                        lf[r](_weighted_inputs(x[1:], self.inputs)) - x[0])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: (
                        lf[r](_weighted_inputs(x[1:], self.inputs))
                        - self.desirable_outputs[unit, r])})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.dot(self.inputs[:, i], x[1:])})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: (
                    np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                    - self.undesirable_outputs[unit, k])})
        bounds = [(0, None)] + [(0, None)] * self.n
        x0_init         = np.zeros(self.n + 1)
        x0_init[0]      = self.desirable_outputs[unit, r_target]
        x0_init[unit+1] = 1.0
        result  = minimize(objective, x0_init, method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [DLMEAVRS] Output max failed: {self.equipment_types[unit]}, r={r_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if result.x is not None else np.max(self.desirable_outputs[:, r_target])

    def __undesirable_output_minimization(self, unit, k_target):
        lf, g = self._lf, self._g
        def objective(x): return x[0]
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:]) - 1}]   # VRS
        for k in range(self.s):
            if k == k_target:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: (
                        np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                        - x[0])})
            else:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: (
                        np.dot(g[k](x[1:]) * self.undesirable_outputs[:, k], np.ones(self.n))
                        - self.undesirable_outputs[unit, k])})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.dot(self.inputs[:, i], x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: (
                    lf[r](_weighted_inputs(x[1:], self.inputs))
                    - self.desirable_outputs[unit, r])})
        min_val = 0.15 * self.undesirable_outputs[unit, k_target]
        max_val = self.undesirable_outputs[unit, k_target]
        bounds  = [(min_val, max_val)] + [(0, None)] * self.n
        result  = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [DLMEAVRS] Undesirable min failed: {self.equipment_types[unit]}, k={k_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if result.x is not None else self.undesirable_outputs[unit, k_target]

    def multi_objective_optimization(self):
        lf, g    = self._lf, self._g
        d_star   = self.inputs_min
        del_star = self.outputs_max
        phi_star = self.undesirable_outputs_min
        beta_res = np.zeros((self.n, self.m + self.r + self.s))

        for unit in range(self.n):
            c = np.concatenate(([0] * self.n, [-1] * (self.m + self.r + self.s)))
            def objective(x): return np.dot(c[self.n:], x[self.n:])
            constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[:self.n]) - 1}]  # VRS
            for i in range(self.m):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i, u=unit: (
                        -np.dot(self.inputs[:, i], x[:self.n])
                        + self.inputs[u, i]
                        - x[self.n + i] * (self.inputs[u, i] - d_star[u, i]))})
            for r in range(self.r):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r, u=unit: (
                        lf[r](_weighted_inputs(x[:self.n], self.inputs))
                        - self.desirable_outputs[u, r]
                        - x[self.n + self.m + r]
                        * (del_star[u, r] - self.desirable_outputs[u, r]))})
            for k in range(self.s):
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k, u=unit: (
                        np.dot(g[k](x[:self.n]) * self.undesirable_outputs[:, k], np.ones(self.n))
                        - self.undesirable_outputs[u, k]
                        + x[self.n + self.m + self.r + k]
                        * (self.undesirable_outputs[u, k] - phi_star[u, k]))})
            bounds = [(0, None)] * self.n + [(0, 0.999999)] * (self.m + self.r + self.s)
            result = minimize(objective,
                              np.zeros(self.n + self.m + self.r + self.s),
                              method='SLSQP', bounds=bounds, constraints=constraints,
                              options={'maxiter': 2000, 'ftol': 1e-8, 'eps': 1e-7})
            if result.success:
                beta_res[unit] = result.x[self.n:]
        return beta_res

    def calculate_input_efficiency(self, unit):
        x0      = self.inputs[unit]
        d_star  = self.inputs_min[unit]
        beta_i0 = self.beta_results[unit, :self.m]
        return np.clip((x0 - beta_i0 * (x0 - d_star)) / (x0 + 1e-10), 0, 1)

    def calculate_output_efficiency(self, unit):
        y0      = self.desirable_outputs[unit]
        delta   = self.outputs_max[unit]
        beta_r0 = self.beta_results[unit, self.m:self.m + self.r]
        return np.clip(y0 / (y0 + beta_r0 * (delta - y0 + 1e-10)), 0, 1)

    def calculate_undesirable_output_efficiency(self, unit):
        c0      = self.undesirable_outputs[unit]
        phi     = self.undesirable_outputs_min[unit]
        beta_k0 = self.beta_results[unit, self.m + self.r:]
        return np.clip((c0 - beta_k0 * (c0 - phi)) / (c0 + 1e-10), 0, 1)

    def calculate_comprehensive_efficiency(self):
        ce = np.zeros(self.n)
        for unit in range(self.n):
            bi  = self.beta_results[unit, :self.m]
            br  = self.beta_results[unit, self.m:self.m + self.r]
            bk  = self.beta_results[unit, self.m + self.r:]
            num = 1 - (1/self.m) * np.sum(
                bi * (self.inputs[unit] - self.inputs_min[unit]) / self.inputs[unit])
            den = 1 + (1/(self.r + self.s)) * (
                np.sum(br * (self.outputs_max[unit] - self.desirable_outputs[unit])
                       / self.desirable_outputs[unit]) +
                np.sum(bk * (self.undesirable_outputs[unit] - self.undesirable_outputs_min[unit])
                       / self.undesirable_outputs[unit]))
            ce[unit] = num / den
        self.comprehensive_efficiency = ce
        return ce

    def plot_efficiency_scores(self, save_dir='.', label=''):
        ind, width = np.arange(self.n), 0.35
        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, width, color='mediumpurple')
        plt.xlabel('Equipment'); plt.ylabel('Comprehensive Efficiency Score')
        plt.title(f'DL-Enhanced MEA (VRS) [{label}]')
        plt.xticks(ind, self.equipment_types, rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'comprehensive_efficiency_{label}.png'),
                    bbox_inches='tight')
        plt.close()

    def fit(self):
        eps = 1e-10
        self.inputs              = np.where(self.inputs <= 0, eps, self.inputs)
        self.desirable_outputs   = np.where(self.desirable_outputs <= 0, eps, self.desirable_outputs)
        self.undesirable_outputs = np.where(self.undesirable_outputs <= 0, eps, self.undesirable_outputs)
        self.inputs_min              = np.zeros((self.n, self.m))
        self.outputs_max             = np.zeros((self.n, self.r))
        self.undesirable_outputs_min = np.zeros((self.n, self.s))
        self.beta_results            = np.zeros((self.n, self.m + self.r + self.s))
        self.input_efficiency              = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency             = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)

        for unit in self.unit_:
            for i in range(self.m):
                self.inputs_min[unit, i] = self.__input_minimization(unit, i)
            for r in range(self.r):
                self.outputs_max[unit, r] = self.__output_maximization(unit, r)
            for k in range(self.s):
                self.undesirable_outputs_min[unit, k] = self.__undesirable_output_minimization(unit, k)

        self.beta_results = self.multi_objective_optimization()

        for unit in self.unit_:
            self.input_efficiency[unit]              = self.calculate_input_efficiency(unit)
            self.output_efficiency[unit]             = self.calculate_output_efficiency(unit)
            self.undesirable_output_efficiency[unit] = self.calculate_undesirable_output_efficiency(unit)

        self.comprehensive_efficiency = self.calculate_comprehensive_efficiency()
        print(f"    Failed operations: {self.failed_operations_count}")