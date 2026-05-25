import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize, curve_fit


# ── Sigmoid definition ────────────────────────────────────────────────────────
def sigmoid(x, L, k, x0):
    return L / (1 + np.exp(-k * (x - x0)))


def fit_sigmoid_for_year(inputs, desirable_outputs, sig_cfg=None):
    """
    Fits a sigmoid to (normalized desirable output vs. mean normalized input).
    Returns f_functions, g_functions, and sigmoid params (or None if fallback).
    g_functions is always identity — as decided.
    """
    # Pull sigmoid settings from config, with safe defaults
    p0       = sig_cfg.get('initial_guess', [1, 15, 0.5]) if sig_cfg else [1, 15, 0.5]
    max_fev  = sig_cfg.get('max_fev', 10000)              if sig_cfg else 10000
    min_dmu  = sig_cfg.get('min_dmu_count', 3)            if sig_cfg else 3

    x_data = inputs.mean(axis=1)            # inputs are already normalized by data_loader
    y_data = desirable_outputs.flatten()    # desirable outputs already normalized

    sigmoid_params = None

    if len(x_data) < min_dmu:
        print(f"    WARNING: Only {len(x_data)} DMU(s) — sigmoid fit skipped, using identity fallback.")
        f_functions = {0: lambda x: x}
    else:
        try:
            popt, _ = curve_fit(sigmoid, x_data, y_data, p0=p0, maxfev=max_fev)
            L, k, x0 = popt
            sigmoid_params = (L, k, x0)
            print(f"    Sigmoid fitted: L={L:.6f}, k={k:.6f}, x0={x0:.6f}")
            f_functions = {0: lambda x, L=L, k=k, x0=x0: sigmoid(x, L, k, x0)}
        except Exception as e:
            print(f"    WARNING: Sigmoid fit failed ({e}) — using identity fallback.")
            f_functions = {0: lambda x: x}

    g_functions = {0: lambda x: x}   # identity for undesirable output always

    return f_functions, g_functions, sigmoid_params


# ── What happens on a failed operation ───────────────────────────────────────
# When result.success is False, the optimizer stopped before fully converging.
# The code does NOT discard the result — it uses result.x[0] (best value found
# so far) as a fallback. This means the score is approximate, not exact.
# Only if result.x is None entirely does it fall back to the original data value.
# Failed operations are counted and printed so you can monitor solution quality.


# ══════════════════════════════════════════════════════════════════════════════
#  NMEACRS  —  Non-linear MEA, Constant Returns to Scale
#  Matches your original Document 7 code exactly, with equipment_types as param
# ══════════════════════════════════════════════════════════════════════════════
class NMEACRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,
                 equipment_types, f_functions, g_functions):
        self.inputs               = inputs
        self.desirable_outputs    = desirable_outputs
        self.undesirable_outputs  = undesirable_outputs
        self.equipment_types      = equipment_types
        # Store as module-level style so lambdas inside methods reference them
        # the same way your original global f_functions/g_functions did
        self._f = f_functions
        self._g = g_functions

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
        f, g = self._f, self._g
        def objective(x): return x[0]
        constraints = []
        # CRS: NO convexity constraint
        for i in range(self.m):
            if i == d_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: x[0] - np.sum(self.inputs[:, i] * x[1:])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: self.inputs[unit, i] - np.sum(self.inputs[:, i] * x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: np.sum(f[r](x[1:]) * self.desirable_outputs[:, r]) - self.desirable_outputs[unit, r]})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - self.undesirable_outputs[unit, k]})
        bounds = [(0, None)] + [(0, None)] * self.n
        result = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                          bounds=bounds, constraints=constraints,
                          options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [NMEACRS] Input min failed: unit={self.equipment_types[unit]}, d_target={d_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if (hasattr(result, 'x') and result.x is not None) else self.inputs[unit, d_target]

    def __output_maximization(self, unit, r_target):
        f, g = self._f, self._g
        def objective(x): return -x[0]
        constraints = []
        # CRS: NO convexity constraint
        for r in range(self.r):
            if r == r_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: -x[0] + np.sum(f[r](x[1:]) * self.desirable_outputs[:, r])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: -self.desirable_outputs[unit, r] + np.sum(f[r](x[1:]) * self.desirable_outputs[:, r])})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.sum(self.inputs[:, i] * x[1:])})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - self.undesirable_outputs[unit, k]})
        min_val = self.desirable_outputs[unit, r_target]
        bounds  = [(min_val, 1.5 * min_val)] + [(0, None)] * self.n
        x0_init = np.ones(self.n + 1) * min_val
        result  = minimize(objective, x0_init, method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [NMEACRS] Output max failed: unit={self.equipment_types[unit]}, r_target={r_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if (hasattr(result, 'x') and result.x is not None) else np.max(self.desirable_outputs[:, r_target])

    def __undesirable_output_minimization(self, unit, k_target):
        f, g = self._f, self._g
        def objective(x): return x[0]
        constraints = []
        # CRS: NO convexity constraint
        for k in range(self.s):
            if k == k_target:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - x[0]})
            else:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - self.undesirable_outputs[unit, k]})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.sum(self.inputs[:, i] * x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: np.sum(f[r](x[1:]) * self.desirable_outputs[:, r]) - self.desirable_outputs[unit, r]})
        min_val = 0.15 * self.undesirable_outputs[unit, k_target]
        max_val = self.undesirable_outputs[unit, k_target]
        bounds  = [(min_val, max_val)] + [(0, None)] * self.n
        result  = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [NMEACRS] Undesirable min failed: unit={self.equipment_types[unit]}, k_target={k_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if (hasattr(result, 'x') and result.x is not None) else self.undesirable_outputs[unit, k_target]

    def multi_objective_optimization(self):
        """Matches your original multi_objective_optimization exactly."""
        f, g = self._f, self._g
        d_i0_results    = self.inputs_min
        delta_r0_results = self.outputs_max
        phi_k0_results  = self.undesirable_outputs_min
        beta_results    = np.zeros((self.n, self.m + self.r + self.s))

        for unit in range(self.n):
            c = np.concatenate(([0] * self.n, [-1] * (self.m + self.r + self.s)))
            def objective(x): return np.dot(c[self.n:], x[self.n:])
            constraints = []
            # CRS: NO convexity constraint
            for i in range(self.m):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i, u=unit: (
                        -np.sum(self.inputs[:, i] * x[:self.n])
                        + self.inputs[u, i]
                        - x[self.n + i] * (self.inputs[u, i] - d_i0_results[u, i]))})
            for r in range(self.r):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r, u=unit: (
                        np.sum(self.desirable_outputs[:, r] * f[r](x[:self.n]))
                        - self.desirable_outputs[u, r]
                        - x[self.n + self.m + r] * (delta_r0_results[u, r] - self.desirable_outputs[u, r]))})
            for k in range(self.s):
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k, u=unit: (
                        np.sum(g[k](x[:self.n]) * self.undesirable_outputs[:, k])
                        - self.undesirable_outputs[u, k]
                        + x[self.n + self.m + self.r + k] * (self.undesirable_outputs[u, k] - phi_k0_results[u, k]))})
            bounds = [(0, None)] * self.n + [(0, 0.999999)] * (self.m + self.r + self.s)
            result = minimize(objective, np.zeros(self.n + self.m + self.r + self.s),
                              method='SLSQP', bounds=bounds, constraints=constraints,
                              options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
            if result.success:
                beta_results[unit] = result.x[self.n:]
        return beta_results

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
            num = 1 - (1 / self.m) * np.sum(bi * (self.inputs[unit] - self.inputs_min[unit]) / self.inputs[unit])
            den = 1 + (1 / (self.r + self.s)) * (
                np.sum(br * (self.outputs_max[unit] - self.desirable_outputs[unit]) / self.desirable_outputs[unit]) +
                np.sum(bk * (self.undesirable_outputs[unit] - self.undesirable_outputs_min[unit]) / self.undesirable_outputs[unit]))
            ce[unit] = num / den
        self.comprehensive_efficiency = ce
        return ce

    def plot_efficiency_scores(self, save_dir='.', label=''):
        ind   = np.arange(self.n)
        width = 0.35
        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, width, color='darkorange')
        plt.xlabel('Equipment')
        plt.ylabel('Comprehensive Efficiency Score')
        plt.title(f'Non-linear MEA (CRS) [{label}]')
        plt.xticks(ind, self.equipment_types, rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'comprehensive_efficiency_{label}.png'), bbox_inches='tight')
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
#  NMEAVRS  —  Non-linear MEA, Variable Returns to Scale
#  Matches your original Document 6 code exactly, with equipment_types as param
# ══════════════════════════════════════════════════════════════════════════════
class NMEAVRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,
                 equipment_types, f_functions, g_functions):
        self.inputs               = inputs
        self.desirable_outputs    = desirable_outputs
        self.undesirable_outputs  = undesirable_outputs
        self.equipment_types      = equipment_types
        self._f = f_functions
        self._g = g_functions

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
        f, g = self._f, self._g
        def objective(x): return x[0]
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:]) - 1}]  # VRS
        for i in range(self.m):
            if i == d_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: x[0] - np.sum(self.inputs[:, i] * x[1:])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i: self.inputs[unit, i] - np.sum(self.inputs[:, i] * x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: np.sum(f[r](x[1:]) * self.desirable_outputs[:, r]) - self.desirable_outputs[unit, r]})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - self.undesirable_outputs[unit, k]})
        bounds = [(0, None)] + [(0, None)] * self.n
        result = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                          bounds=bounds, constraints=constraints,
                          options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [NMEAVRS] Input min failed: unit={self.equipment_types[unit]}, d_target={d_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if (hasattr(result, 'x') and result.x is not None) else self.inputs[unit, d_target]

    def __output_maximization(self, unit, r_target):
        f, g = self._f, self._g
        def objective(x): return -x[0]
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:]) - 1}]  # VRS
        for r in range(self.r):
            if r == r_target:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: -x[0] + np.sum(f[r](x[1:]) * self.desirable_outputs[:, r])})
            else:
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r: -self.desirable_outputs[unit, r] + np.sum(f[r](x[1:]) * self.desirable_outputs[:, r])})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.sum(self.inputs[:, i] * x[1:])})
        for k in range(self.s):
            constraints.append({'type': 'eq',
                'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - self.undesirable_outputs[unit, k]})
        min_val = self.desirable_outputs[unit, r_target]
        bounds  = [(min_val, 1.5 * min_val)] + [(0, None)] * self.n
        x0_init = np.ones(self.n + 1) * min_val
        result  = minimize(objective, x0_init, method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [NMEAVRS] Output max failed: unit={self.equipment_types[unit]}, r_target={r_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if (hasattr(result, 'x') and result.x is not None) else np.max(self.desirable_outputs[:, r_target])

    def __undesirable_output_minimization(self, unit, k_target):
        f, g = self._f, self._g
        def objective(x): return x[0]
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:]) - 1}]  # VRS
        for k in range(self.s):
            if k == k_target:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - x[0]})
            else:
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k: np.sum(g[k](x[1:]) * self.undesirable_outputs[:, k]) - self.undesirable_outputs[unit, k]})
        for i in range(self.m):
            constraints.append({'type': 'ineq',
                'fun': lambda x, i=i: self.inputs[unit, i] - np.sum(self.inputs[:, i] * x[1:])})
        for r in range(self.r):
            constraints.append({'type': 'ineq',
                'fun': lambda x, r=r: np.sum(f[r](x[1:]) * self.desirable_outputs[:, r]) - self.desirable_outputs[unit, r]})
        min_val = 0.15 * self.undesirable_outputs[unit, k_target]
        max_val = self.undesirable_outputs[unit, k_target]
        bounds  = [(min_val, max_val)] + [(0, None)] * self.n
        result  = minimize(objective, np.zeros(self.n + 1), method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
        if result.success:
            return result.x[0]
        print(f"    [NMEAVRS] Undesirable min failed: unit={self.equipment_types[unit]}, k_target={k_target} — {result.message}")
        self.failed_operations_count += 1
        return result.x[0] if (hasattr(result, 'x') and result.x is not None) else self.undesirable_outputs[unit, k_target]

    def multi_objective_optimization(self):
        f, g = self._f, self._g
        d_i0_results     = self.inputs_min
        delta_r0_results = self.outputs_max
        phi_k0_results   = self.undesirable_outputs_min
        beta_results     = np.zeros((self.n, self.m + self.r + self.s))

        for unit in range(self.n):
            c = np.concatenate(([0] * self.n, [-1] * (self.m + self.r + self.s)))
            def objective(x): return np.dot(c[self.n:], x[self.n:])
            constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[:self.n]) - 1}]  # VRS
            for i in range(self.m):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, i=i, u=unit: (
                        -np.sum(self.inputs[:, i] * x[:self.n])
                        + self.inputs[u, i]
                        - x[self.n + i] * (self.inputs[u, i] - d_i0_results[u, i]))})
            for r in range(self.r):
                constraints.append({'type': 'ineq',
                    'fun': lambda x, r=r, u=unit: (
                        np.sum(self.desirable_outputs[:, r] * f[r](x[:self.n]))
                        - self.desirable_outputs[u, r]
                        - x[self.n + self.m + r] * (delta_r0_results[u, r] - self.desirable_outputs[u, r]))})
            for k in range(self.s):
                constraints.append({'type': 'eq',
                    'fun': lambda x, k=k, u=unit: (
                        np.sum(g[k](x[:self.n]) * self.undesirable_outputs[:, k])
                        - self.undesirable_outputs[u, k]
                        + x[self.n + self.m + self.r + k] * (self.undesirable_outputs[u, k] - phi_k0_results[u, k]))})
            bounds = [(0, None)] * self.n + [(0, 0.999999)] * (self.m + self.r + self.s)
            result = minimize(objective, np.zeros(self.n + self.m + self.r + self.s),
                              method='SLSQP', bounds=bounds, constraints=constraints,
                              options={'maxiter': 2000, 'ftol': 1e-10, 'eps': 1e-7})
            if result.success:
                beta_results[unit] = result.x[self.n:]
        return beta_results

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
            num = 1 - (1 / self.m) * np.sum(bi * (self.inputs[unit] - self.inputs_min[unit]) / self.inputs[unit])
            den = 1 + (1 / (self.r + self.s)) * (
                np.sum(br * (self.outputs_max[unit] - self.desirable_outputs[unit]) / self.desirable_outputs[unit]) +
                np.sum(bk * (self.undesirable_outputs[unit] - self.undesirable_outputs_min[unit]) / self.undesirable_outputs[unit]))
            ce[unit] = num / den
        self.comprehensive_efficiency = ce
        return ce

    def plot_efficiency_scores(self, save_dir='.', label=''):
        ind   = np.arange(self.n)
        width = 0.35
        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, width, color='seagreen')
        plt.xlabel('Equipment')
        plt.ylabel('Comprehensive Efficiency Score')
        plt.title(f'Non-linear MEA (VRS) [{label}]')
        plt.xticks(ind, self.equipment_types, rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'comprehensive_efficiency_{label}.png'), bbox_inches='tight')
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