import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.optimize import minimize, linprog

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow.keras.backend as K
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='keras')


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — Train DL frontier model + pre-evaluate frontier values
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
    Train one DL model per desirable output, then pre-evaluate frontier values
    at every DMU's actual input point.

    KEY DESIGN DECISION
    -------------------
    Rather than calling the DL model inside SLSQP constraints (which creates
    a non-convex feasibility problem that causes linesearch failures), we
    pre-compute:
        dl_frontier[r, j] = f_r*(x_j)   for every DMU j

    These scalar values are then used as fixed constants inside the LP/NLP
    constraints — identical in structure to linear MEA, but with DL-predicted
    reference values instead of observed data values.  This guarantees the
    constraints remain linear in lambda, so SLSQP (and even linprog) can
    solve them reliably.

    Returns
    -------
    dl_frontier : np.array [r, n]
        Pre-evaluated DL output predictions for each DMU.
        dl_frontier[r, j] = predicted desirable output r for DMU j.
    """
    epochs     = dl_cfg.get('epochs', 200)
    batch_size = dl_cfg.get('batch_size', 16)
    r_count    = desirable_outputs.shape[1]
    n          = inputs.shape[0]

    dl_frontier = np.zeros((r_count, n))

    for r in range(r_count):
        y = desirable_outputs[:, r].astype(np.float32)

        model = _build_model(input_dim=inputs.shape[1], dl_cfg=dl_cfg)
        print(f"    Training DL frontier model for output {r}  "
              f"(epochs={epochs}, batch={batch_size})...")
        model.fit(inputs.astype(np.float32), y,
                  epochs=epochs, batch_size=batch_size, verbose=0)

        # Pre-evaluate at every DMU's actual input
        preds = model.predict(inputs.astype(np.float32), verbose=0).flatten()
        # Clip to [0,1] — predictions should be in normalized space
        preds = np.clip(preds, 0.0, 1.0)
        dl_frontier[r] = preds

        print(f"    Output {r} DL frontier range: "
              f"[{preds.min():.4f}, {preds.max():.4f}]")

    return dl_frontier


# ══════════════════════════════════════════════════════════════════════════════
#  DLMEACRS  —  DL-Enhanced MEA, Constant Returns to Scale
#
#  Structure: identical to MEACRS (linear), but everywhere the observed
#  desirable_outputs[j, r] appears in frontier constraints, we substitute
#  dl_frontier[r, j] — the DL-predicted frontier value for DMU j.
#
#  This means:
#    - All constraints are LINEAR in lambda  →  linprog used (same as MEACRS)
#    - No nonlinear solver needed for stage 1/2/3 sub-problems
#    - Only multi_objective_optimization uses SLSQP (beta variables)
# ══════════════════════════════════════════════════════════════════════════════

class DLMEACRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,
                 equipment_types, dl_frontier):
        """
        dl_frontier : np.array [r, n]  from train_dl_frontier()
        """
        self.inputs               = inputs
        self.desirable_outputs    = desirable_outputs
        self.undesirable_outputs  = undesirable_outputs
        self.equipment_types      = equipment_types
        self.dl_frontier          = dl_frontier   # shape [r, n]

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

    # ── Input minimization (linprog, linear in lambda) ────────────────────────
    def __input_minimization(self, unit, d_target):
        # Objective: minimize d_i0  →  c = [1, 0, 0, ..., 0]
        c = np.zeros(self.n + 1)
        c[0] = 1.0

        # Input constraints (same as MEACRS)
        A_ub_input = np.zeros((self.m, self.n + 1))
        b_ub_input = np.zeros(self.m)
        for i in range(self.m):
            if i == d_target:
                A_ub_input[i, 0]  = -1.0
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i]     = 0.0
            else:
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i]     = self.inputs[unit, i]

        # Desirable output constraints — use dl_frontier[r, j] instead of y[j,r]
        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)
        for r in range(self.r):
            A_ub_desirable[r, 1:] = -self.dl_frontier[r]   # -f*(x_j)
            b_ub_desirable[r]     = -self.desirable_outputs[unit, r]

        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # Undesirable output equality (identity g, linear)
        A_eq = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq = self.undesirable_outputs[unit]

        bounds = [(0, None)] + [(0, None)] * self.n
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if result.success:
            return result.fun
        self.failed_operations_count += 1
        return self.inputs[unit, d_target]

    # ── Output maximization ───────────────────────────────────────────────────
    def __output_maximization(self, unit, r_target):
        # Objective: maximize delta_r0  →  minimize -delta_r0
        c = np.zeros(self.n + 1)
        c[0] = -1.0

        # Desirable output constraints
        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)
        for r in range(self.r):
            if r == r_target:
                A_ub_desirable[r, 0]  = 1.0
                A_ub_desirable[r, 1:] = -self.dl_frontier[r]
                b_ub_desirable[r]     = 0.0
            else:
                A_ub_desirable[r, 1:] = -self.dl_frontier[r]
                b_ub_desirable[r]     = -self.desirable_outputs[unit, r]

        # Input constraints
        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        A_ub = np.vstack([A_ub_desirable, A_ub_input])
        b_ub = np.hstack([b_ub_desirable, b_ub_input])

        A_eq = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq = self.undesirable_outputs[unit]

        bounds = [(0, None)] + [(0, None)] * self.n
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if result.success:
            return -result.fun
        self.failed_operations_count += 1
        return np.max(self.dl_frontier[r_target])

    # ── Undesirable output minimization ───────────────────────────────────────
    def __undesirable_output_minimization(self, unit, k_target):
        c = np.zeros(self.n + 1)
        c[0] = 1.0

        A_eq_undesirable = np.zeros((self.s, self.n + 1))
        b_eq_undesirable = np.zeros(self.s)
        for k in range(self.s):
            if k == k_target:
                A_eq_undesirable[k, 0]  = -1.0
                A_eq_undesirable[k, 1:] = self.undesirable_outputs[:, k]
                b_eq_undesirable[k]     = 0.0
            else:
                A_eq_undesirable[k, 1:] = self.undesirable_outputs[:, k]
                b_eq_undesirable[k]     = self.undesirable_outputs[unit, k]

        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        # Desirable output lower bound using dl_frontier
        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)
        for r in range(self.r):
            A_ub_desirable[r, 1:] = -self.dl_frontier[r]
            b_ub_desirable[r]     = -self.desirable_outputs[unit, r]

        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        bounds = [(0, None)] + [(0, None)] * self.n
        result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=A_eq_undesirable, b_eq=b_eq_undesirable,
                         bounds=bounds, method='highs')
        if result.success:
            return result.fun
        self.failed_operations_count += 1
        return self.undesirable_outputs[unit, k_target]

    # ── Multi-objective optimization (SLSQP, linear constraints) ─────────────
    def multi_objective_optimization(self):
        d_star   = self.inputs_min
        del_star = self.outputs_max
        phi_star = self.undesirable_outputs_min
        beta_res = np.zeros((self.n, self.m + self.r + self.s))

        for unit in range(self.n):
            c = np.concatenate(([0.0] * self.n, [-1.0] * (self.m + self.r + self.s)))
            def objective(x, c=c): return np.dot(c[self.n:], x[self.n:])

            constraints = []
            for i in range(self.m):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i, u=unit: (
                        -np.dot(self.inputs[:, i], x[:self.n])
                        + self.inputs[u, i]
                        - x[self.n + i] * (self.inputs[u, i] - d_star[u, i]))})
            for r in range(self.r):
                # DL frontier values are constants here (pre-evaluated per DMU)
                # Constraint: Σ λ_j · f*(x_j) >= y_r0 + β*(δ*-y_r0)
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r, u=unit: (
                        np.dot(self.dl_frontier[r], x[:self.n])
                        - self.desirable_outputs[u, r]
                        - x[self.n + self.m + r]
                        * (del_star[u, r] - self.desirable_outputs[u, r]))})
            for k in range(self.s):
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k, u=unit: (
                        np.dot(self.undesirable_outputs[:, k], x[:self.n])
                        - self.undesirable_outputs[u, k]
                        + x[self.n + self.m + self.r + k]
                        * (self.undesirable_outputs[u, k] - phi_star[u, k]))})

            # Warm-start: put all lambda weight on current unit (always feasible)
            x0_warm = np.zeros(self.n + self.m + self.r + self.s)
            x0_warm[unit] = 1.0
            bounds = [(0, None)] * self.n + [(0, 0.999999)] * (self.m + self.r + self.s)
            result = minimize(objective, x0_warm,
                              method='SLSQP', bounds=bounds, constraints=constraints,
                              options={'maxiter': 3000, 'ftol': 1e-7, 'eps': 1e-7})
            if result.success:
                beta_res[unit] = result.x[self.n:]
        return beta_res

    # ── Efficiency calculations ───────────────────────────────────────────────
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
            ce[unit] = np.clip(num / den,0.0,1.0)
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
#  Adds convexity constraint sum(lambda) = 1 to every sub-problem
# ══════════════════════════════════════════════════════════════════════════════

class DLMEAVRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,
                 equipment_types, dl_frontier):
        self.inputs               = inputs
        self.desirable_outputs    = desirable_outputs
        self.undesirable_outputs  = undesirable_outputs
        self.equipment_types      = equipment_types
        self.dl_frontier          = dl_frontier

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
        c = np.zeros(self.n + 1);  c[0] = 1.0

        A_ub_input = np.zeros((self.m, self.n + 1))
        b_ub_input = np.zeros(self.m)
        for i in range(self.m):
            if i == d_target:
                A_ub_input[i, 0]  = -1.0
                A_ub_input[i, 1:] = self.inputs[:, i]
            else:
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i]     = self.inputs[unit, i]

        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)
        for r in range(self.r):
            A_ub_desirable[r, 1:] = -self.dl_frontier[r]
            b_ub_desirable[r]     = -self.desirable_outputs[unit, r]

        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # VRS: equality = [undesirable; sum(lambda)=1]
        A_eq_u  = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq_u  = self.undesirable_outputs[unit]
        A_eq_v  = np.hstack([[0.0], np.ones(self.n)]).reshape(1, -1)
        b_eq_v  = np.array([1.0])
        A_eq    = np.vstack([A_eq_u, A_eq_v])
        b_eq    = np.hstack([b_eq_u, b_eq_v])

        bounds = [(0, None)] + [(0, None)] * self.n
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if result.success:
            return result.fun
        self.failed_operations_count += 1
        return self.inputs[unit, d_target]

    def __output_maximization(self, unit, r_target):
        c = np.zeros(self.n + 1);  c[0] = -1.0

        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)
        for r in range(self.r):
            if r == r_target:
                A_ub_desirable[r, 0]  = 1.0
                A_ub_desirable[r, 1:] = -self.dl_frontier[r]
            else:
                A_ub_desirable[r, 1:] = -self.dl_frontier[r]
                b_ub_desirable[r]     = -self.desirable_outputs[unit, r]

        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        A_ub = np.vstack([A_ub_desirable, A_ub_input])
        b_ub = np.hstack([b_ub_desirable, b_ub_input])

        A_eq_u  = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq_u  = self.undesirable_outputs[unit]
        A_eq_v  = np.hstack([[0.0], np.ones(self.n)]).reshape(1, -1)
        b_eq_v  = np.array([1.0])
        A_eq    = np.vstack([A_eq_u, A_eq_v])
        b_eq    = np.hstack([b_eq_u, b_eq_v])

        bounds = [(0, None)] + [(0, None)] * self.n
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if result.success:
            return -result.fun
        self.failed_operations_count += 1
        return np.max(self.dl_frontier[r_target])

    def __undesirable_output_minimization(self, unit, k_target):
        c = np.zeros(self.n + 1);  c[0] = 1.0

        A_eq_u = np.zeros((self.s, self.n + 1))
        b_eq_u = np.zeros(self.s)
        for k in range(self.s):
            if k == k_target:
                A_eq_u[k, 0]  = -1.0
                A_eq_u[k, 1:] = self.undesirable_outputs[:, k]
            else:
                A_eq_u[k, 1:] = self.undesirable_outputs[:, k]
                b_eq_u[k]     = self.undesirable_outputs[unit, k]

        A_eq_v = np.hstack([[0.0], np.ones(self.n)]).reshape(1, -1)
        b_eq_v = np.array([1.0])
        A_eq   = np.vstack([A_eq_u, A_eq_v])
        b_eq   = np.hstack([b_eq_u, b_eq_v])

        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]
        A_ub_des   = np.zeros((self.r, self.n + 1))
        b_ub_des   = np.zeros(self.r)
        for r in range(self.r):
            A_ub_des[r, 1:] = -self.dl_frontier[r]
            b_ub_des[r]     = -self.desirable_outputs[unit, r]

        A_ub = np.vstack([A_ub_input, A_ub_des])
        b_ub = np.hstack([b_ub_input, b_ub_des])

        bounds = [(0, None)] + [(0, None)] * self.n
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
        if result.success:
            return result.fun
        self.failed_operations_count += 1
        return self.undesirable_outputs[unit, k_target]

    def multi_objective_optimization(self):
        d_star   = self.inputs_min
        del_star = self.outputs_max
        phi_star = self.undesirable_outputs_min
        beta_res = np.zeros((self.n, self.m + self.r + self.s))

        for unit in range(self.n):
            c = np.concatenate(([0.0] * self.n, [-1.0] * (self.m + self.r + self.s)))
            def objective(x, c=c): return np.dot(c[self.n:], x[self.n:])
            constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[:self.n]) - 1}]
            for i in range(self.m):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i, u=unit: (
                        -np.dot(self.inputs[:, i], x[:self.n])
                        + self.inputs[u, i]
                        - x[self.n + i] * (self.inputs[u, i] - d_star[u, i]))})
            for r in range(self.r):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r, u=unit: (
                        np.dot(self.dl_frontier[r], x[:self.n])
                        - self.desirable_outputs[u, r]
                        - x[self.n + self.m + r]
                        * (del_star[u, r] - self.desirable_outputs[u, r]))})
            for k in range(self.s):
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k, u=unit: (
                        np.dot(self.undesirable_outputs[:, k], x[:self.n])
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
            ce[unit] = np.clip(num / den,0.0,1.0)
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