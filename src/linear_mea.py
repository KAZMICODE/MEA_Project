import os
import pandas as pd
import random as rd
import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt
import seaborn as sns


class MEACRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs, equipment_types):
        """
        Initialize the MEA object with input data
        :param inputs: numpy array, input matrix n x m
        :param desirable_outputs: numpy array, output matrix n x r
        :param undesirable_outputs: numpy array, undesirable output matrix n x s
        """

        # Initialize input, output, and undesirable output data
        self.inputs = inputs
        self.desirable_outputs = desirable_outputs
        self.undesirable_outputs = undesirable_outputs
        self.equipment_types = equipment_types
        # Parameters
        self.n = inputs.shape[0]  # number of entities (observations)
        self.m = inputs.shape[1]  # number of inputs (variables, features)
        self.r = desirable_outputs.shape[1]  # number of desirable outputs
        self.s = undesirable_outputs.shape[1]  # number of undesirable outputs

        # Iterators
        self.unit_ = range(self.n)
        self.input_ = range(self.m)
        self.desirable_output_ = range(self.r)
        self.undesirable_output_ = range(self.s)

         # Result arrays
        self.input_efficiency = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)
        self.comprehensive_efficiency = np.zeros(self.n, dtype=float)

        # Optimization results
        self.inputs_min = np.zeros((self.n, self.m))
        self.outputs_max = np.zeros((self.n, self.r))
        self.undesirable_outputs_min = np.zeros((self.n, self.s))
        self.beta_results = np.zeros((self.n, self.m + self.r + self.s))
        self.names = []
        pass
        
    def __input_minimization(self, unit, d_target):
        # Objective function coefficients (minimize d_i0)
        c = np.zeros(self.n + 1)
        c[0] = 1  # Minimize d_i0 (linprog minimizes)

        # Inequality constraints for inputs
        A_ub_input = np.zeros((self.m, self.n + 1))
        b_ub_input = np.zeros(self.m)
        for i in range(self.m):
            if i == d_target:
                A_ub_input[i, 0] = -1  # Coefficient for d_i0 in target input constraint
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i] = 0 
            else:
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i] = self.inputs[unit, i]

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.hstack([np.zeros((self.r, 1)), -self.desirable_outputs.T])
        b_ub_desirable = -self.desirable_outputs[unit]

        # Combine A_ub and b_ub
        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # Equality constraints for undesirable outputs
        A_eq = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq = self.undesirable_outputs[unit]

        # Bounds for each variable in x (d_i0 and lambdas)
        x_bounds = [(0, None)] + [(0, None) for _ in range(self.n)]

        # Solve the linear programming problem
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')

        if result.success:
            return result.fun  # Return d_i0_star for this unit and input
        else:
            return None  # No solution found
        #d_i0_star_unit = result.x[0]
        #return d_i0_star_unit
    def get_input_minimization_results(self):
        return self.inputs_min

    def __output_maximization(self, unit, r_target):
        # Objective function coefficients (maximize δ_r0)
        c = np.zeros(self.n + 1)
        c[0] = -1  # Maximize δ_r0 (Note: linprog minimizes, hence -1)

        # Inequality constraints for desirable outputs (including target)
        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)

        # Constraints for target output
        A_ub_desirable[r_target, 0] = 1  # Coefficient for δ_r0 in target output constraint
        A_ub_desirable[r_target, 1:] = -self.desirable_outputs[:, r_target]
        b_ub_desirable[r_target] = 0

        # Constraints for other outputs
        for r in range(self.r):
            if r != r_target:
                A_ub_desirable[r, 1:] = -self.desirable_outputs[:, r]
                b_ub_desirable[r] = -self.desirable_outputs[unit, r]

        # Inequality constraints for inputs
        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        # Combine A_ub and b_ub
        A_ub = np.vstack([A_ub_desirable, A_ub_input])
        b_ub = np.hstack([b_ub_desirable, b_ub_input])

        # Equality constraints for undesirable outputs
        A_eq = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq = self.undesirable_outputs[unit]

        # Bounds for each variable in x (δ_r0 and lambdas)
        x_bounds = [(0, None)] + [(0, None) for _ in range(self.n)]  # δ_r0 and all lambda_j >= 0

        # Solve the linear programming problem
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')
        return -result.fun  # Assuming this is delta_r0_star for the unit
        #delta_r0_star_unit = -result.x[0]
        #return delta_r0_star_unit
    def get_output_maximization_results(self):
        return self.outputs_max

    def __undesirable_output_minimization(self, unit, k_target):
        # Objective function coefficients (minimize φ_k0)
        c = np.zeros(self.n + 1)
        c[0] = 1  # Minimize φ_k0

        # Equality constraints for undesirable outputs
        A_eq = np.zeros((self.s, self.n + 1))
        b_eq = np.zeros(self.s)
        for k in range(self.s):
            if k == k_target:
                A_eq[k, 0] = -1  # Coefficient for φ_k0 in target output constraint
                A_eq[k, 1:] = self.undesirable_outputs[:, k]
                b_eq[k] = 0  # Set target output to be minimized
            else:
                A_eq[k, 1:] = self.undesirable_outputs[:, k]
                b_eq[k] = self.undesirable_outputs[unit, k]

        # Inequality constraints for inputs
        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.hstack([np.zeros((self.r, 1)), -self.desirable_outputs.T])
        b_ub_desirable = -self.desirable_outputs[unit]

        # Combine A_ub and b_ub
        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # Bounds for each variable in x (φ_k0 and lambdas)
        x_bounds = [(0, None)] + [(0, None) for _ in range(self.n)]

        # Solve the linear programming problem
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')
        if result.success:
            return result.fun  # Return φ_k0_star for this unit and undesirable output
        else:
            return None  # No solution found
        #phi_k0_star_unit =  result.x[0] 
        #return phi_k0_star_unit
    def get_undesirable_output_minimization_results(self):
        return self.undesirable_outputs_min
           
            ##assert len(d_star) == self.m, "The length of d_star must match the number of inputs (m)."
            ##assert len(delta_star) == self.r, "The length of delta_star must match the number of desirable outputs (r)."
            ##assert len(phi_star) == self.s, "The length of phi_star must match the number of undesirable outputs (s)."

            
    def __multi_objective_optimization(self, unit):
        """
        Perform multi-objective optimization for a specific unit.
        :param unit: the index of the unit (DMU)
        """
        d_star = self.inputs_min[unit]  # Optimal input values from previous optimization
        delta_star = self.outputs_max[unit]  # Optimal desirable output values from previous optimization
        phi_star = self.undesirable_outputs_min[unit]  # Optimal undesirable output values from previous optimization

        # Objective function coefficients
        c = np.concatenate(([0] * self.n, [-1] * (self.m + self.r + self.s)))

        # Inequality constraints for inputs
        A_ub_input = np.zeros((self.m, self.n + self.m + self.r + self.s))
        for i in range(self.m):
            A_ub_input[i, :self.n] = self.inputs[:, i]  # Coefficients for lambda_j
            A_ub_input[i, self.n + i] = self.inputs[unit, i] - d_star[i]  # Coefficient for beta_i0
        b_ub_input = self.inputs[unit]  # Right hand side

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.zeros((self.r, self.n + self.m + self.r + self.s))
        for j in range(self.r):
            A_ub_desirable[j, :self.n] = -self.desirable_outputs[:, j]  # Negative coefficients for lambda_j
            A_ub_desirable[j, self.n + self.m + j] = delta_star[j] - self.desirable_outputs[unit, j]  # Coefficient for beta_r0
        b_ub_desirable = -self.desirable_outputs[unit]  # Right hand side

        # Equality constraints for undesirable outputs
        A_eq_undesirable = np.zeros((self.s, self.n + self.m + self.r + self.s))
        for k in range(self.s):
            A_eq_undesirable[k, :self.n] = self.undesirable_outputs[:, k]  # Coefficients for lambda_j
            A_eq_undesirable[k, self.n + self.m + self.r + k] = self.undesirable_outputs[unit, k] - phi_star[k]  # Coefficient for beta_k0
        b_eq_undesirable = self.undesirable_outputs[unit]  # Right hand side

        # Combine A_ub and b_ub
        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # Bounds for variables
        x_bounds = [(0, None) for _ in range(self.n)] + [(0, 1) for _ in range(self.m + self.r + self.s)]

        # Solve the linear programming problem
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq_undesirable, b_eq=b_eq_undesirable, bounds=x_bounds, method='highs')

        if result.success:
            return result.x[self.n:]  # Extract beta values
        else:
            return None  # No solution found
        
    def get_multi_objective_optimization(self):
        """
        Get the results of Beta values  for each unit.
        """
        return self.beta_results
    
    def calculate_input_efficiency(self, unit):
        """
        Calculate the MEA efficiency value of each input variable for a DMU.
        :param unit: the index of the DMU
        :return: MEA efficiency values for each input variable (numpy array).
        """
        x0 = self.inputs[unit]  # Actual input levels for the DMU
        d_i0_star = self.inputs_min[unit]  # Optimal input values from previous optimization

        # Extract beta_i0 values for the current DMU from multi-objective optimization results
        beta_i0_star = self.beta_results[unit, :self.m]

        # Calculate the MEA efficiency value for each input variable
        theta_i = (x0 - beta_i0_star * (x0 - d_i0_star)) / x0
        return theta_i
    
    def calculate_output_efficiency(self, unit):
        """
        Calculate the MEA efficiency value of each desirable output variable for a DMU.
        :param unit: the index of the DMU
        :return: MEA efficiency values for each desirable output variable (numpy array).
        """
        y0 = self.desirable_outputs[unit]  # Actual desirable output levels for the DMU
        delta_r0_star = self.outputs_max[unit]  # Optimal desirable output values from previous optimization

        # Extract beta_r0 values for the current DMU from multi-objective optimization results
        beta_r0_star = self.beta_results[unit, self.m:self.m+self.r]

        # Calculate the MEA efficiency value for each desirable output variable
        theta_r = y0 / (y0 + beta_r0_star * (delta_r0_star - y0))
        return theta_r

    def calculate_undesirable_output_efficiency(self, unit):
        """
        Calculate the MEA efficiency value of each undesirable output variable for a DMU.
        :param unit: the index of the DMU
        :return: MEA efficiency values for each undesirable output variable (numpy array).
        """
        c0 = self.undesirable_outputs[unit]  # Actual undesirable output levels for the DMU
        phi_k0_star = self.undesirable_outputs_min[unit]  # Optimal undesirable output values from previous optimization

        # Extract beta_k0 values for the current DMU from multi-objective optimization results
        beta_k0_star = self.beta_results[unit, self.m + self.r:self.m + self.r + self.s]

        # Calculate the MEA efficiency value for each undesirable output variable
        theta_k = (c0 - beta_k0_star * (c0 - phi_k0_star)) / c0
        return theta_k
    
    def calculate_comprehensive_efficiency(self):
        """
        Calculate the comprehensive MEA efficiency score for each DMU.
        :return: Comprehensive MEA efficiency scores for each DMU (numpy array).
        """
        # Initialize an array to store comprehensive efficiency for each DMU
        comprehensive_efficiency = np.zeros(self.n)

        for unit in range(self.n):
            # Extract beta_i0, beta_r0, and beta_k0 for the current DMU
            beta_i0 = self.beta_results[unit, :self.m]
            beta_r0 = self.beta_results[unit, self.m:self.m+self.r]
            beta_k0 = self.beta_results[unit, self.m+self.r:self.m+self.r+self.s]

            # Calculate numerator and denominator of the comprehensive efficiency formula
            numerator = 1 - ((1 / self.m) * (np.sum(beta_i0 * (self.inputs[unit] - self.inputs_min[unit]) / self.inputs[unit])))
            denominator = 1 + ((1 / (self.r + self.s)) * (
                (np.sum(beta_r0 * (self.outputs_max[unit] - self.desirable_outputs[unit]) / self.desirable_outputs[unit])) +
                (np.sum(beta_k0 * (self.undesirable_outputs[unit] - self.undesirable_outputs_min[unit]) / self.undesirable_outputs[unit]))
            ))
            comprehensive_efficiency[unit] = numerator / denominator

        self.comprehensive_efficiency = comprehensive_efficiency
        return comprehensive_efficiency

    def inefficiency_breakdown_percentages(self, unit):
        # Calculate inefficiencies for each group
        input_ineff = 1 - self.input_efficiency[unit]
        output_ineff = 1 - self.output_efficiency[unit]
        undesir_ineff = 1 - self.undesirable_output_efficiency[unit]

        # Normalize to percentage of total inefficiency
        #input_contrib = input_ineff / input_ineff.sum() * 100 if input_ineff.sum() > 0 else np.zeros_like(input_ineff)
        #output_contrib = output_ineff / output_ineff.sum() * 100 if output_ineff.sum() > 0 else np.zeros_like(output_ineff)
        #undesir_contrib = undesir_ineff / undesir_ineff.sum() * 100 if undesir_ineff.sum() > 0 else np.zeros_like(undesir_ineff)

        input_contrib = input_ineff  * 100 if input_ineff.sum() > 0 else np.zeros_like(input_ineff)
        output_contrib = output_ineff * 100 if output_ineff.sum() > 0 else np.zeros_like(output_ineff)
        undesir_contrib = undesir_ineff  * 100 if undesir_ineff.sum() > 0 else np.zeros_like(undesir_ineff)

        return {
            "input_contribution_percent": input_contrib,
            "output_contribution_percent": output_contrib,
            "undesirable_contribution_percent": undesir_contrib
        }
    
    def plot_efficiency_scores(self, save_dir='.', label=''):
        """
        Plot Comprehensive Efficiency (CE) scores, Input Efficiency scores, and Output Efficiency scores
        for each unit (equipment type) using bar charts.
        """
        equipment_names = self.equipment_types
        ind = np.arange(self.n)
        width = 0.35  # Width of bars for side-by-side plotting where applicable

        # Plot 1: Comprehensive Efficiency Scores
        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, width, color='blue', label='Comprehensive Efficiency')
        plt.xlabel('Equipment')
        plt.ylabel('Comprehensive Efficiency Score')
        plt.title('Comprehensive Efficiency Scores by Equipment')
        plt.xticks(ind, equipment_names, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        #plt.show()
        plt.savefig(os.path.join(save_dir, f'comprehensive_efficiency_{label}.png'), 
                bbox_inches='tight')
        plt.close()

        # Plot 2: Input Efficiency Scores
        plt.figure(figsize=(12, 6))
        for i in range(self.m):
            plt.bar(ind + i * width / self.m, self.input_efficiency[:, i], 
                    width / self.m, label=f'Input {i} Efficiency')
        plt.xlabel('Equipment')
        plt.ylabel('Input Efficiency Score')
        plt.title('Input Efficiency Scores by Equipment')
        plt.xticks(ind, equipment_names, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        #plt.show()
        #plt.savefig('input_efficiency.png')
        #plt.close()

        # Plot 3: Output Efficiency Scores
        plt.figure(figsize=(12, 6))
        for r in range(self.r):
            plt.bar(ind + r * width / self.r, self.output_efficiency[:, r], 
                    width / self.r, label=f'Output {r} Efficiency')
        plt.xlabel('Equipment')
        plt.ylabel('Output Efficiency Score')
        plt.title('Output Efficiency Scores by Equipment')
        plt.xticks(ind, equipment_names, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        #plt.show()
        #plt.savefig('output_efficiency.png')
        #plt.close()

    def plot_variable_wise_inefficiency_breakdown(self):
        equipment_names = self.equipment_types
        ineff_breakdowns = [self.inefficiency_breakdown_percentages(i) for i in self.unit_]

        labels = ["Operation Duration", "Energy Consumption", "Cargo Handled", "CO₂ Emission"]
        colors = ['red', 'green', 'goldenrod', 'orange']

        n = self.n
        ind = np.arange(n)
        width = 0.7

        fig, ax = plt.subplots(figsize=(16, 8))

        # Gather per-variable contributions across all units
        input_0 = [bd['input_contribution_percent'][0] for bd in ineff_breakdowns]
        input_1 = [bd['input_contribution_percent'][1] for bd in ineff_breakdowns]
        output_0 = [bd['output_contribution_percent'][0] for bd in ineff_breakdowns]
        undesir_0 = [bd['undesirable_contribution_percent'][0] for bd in ineff_breakdowns]

        # Stack each on top of the other
        bottom = np.zeros(n)
        for data, label, color in zip(
            [input_0, input_1, output_0, undesir_0],
            labels, colors
        ):
            ax.bar(ind, data, width, bottom=bottom, label=label, color=color)
            bottom = np.array(bottom) + np.array(data)

        ax.set_ylabel('Percent Contribution to Total Inefficiency')
        ax.set_title('Variable-wise Inefficiency Contribution by Equipment')
        ax.set_xticks(ind)
        ax.set_xticklabels(equipment_names, rotation=45, ha='right')
        ax.legend()
        #plt.tight_layout()
        #plt.show()
        #plt.savefig('variable_wise_inefficiency.png')
        #plt.close()


    def get_comprehensive_efficiency_results(self):
        return self.comprehensive_efficiency    
    def fit(self):
        # Initialize arrays to store the optimal values from the optimizations for all units
        self.beta_results = np.zeros((self.n, self.m + self.r + self.s))

        # Reset results arrays to ensure correct dimensions
        self.inputs_min = np.zeros((self.n, self.m))
        self.outputs_max = np.zeros((self.n, self.r))
        self.undesirable_outputs_min = np.zeros((self.n, self.s))
        self.input_efficiency = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)

        # Perform MEA process for each DMU
        for unit in self.unit_:
            # Input Minimization for each input
            for i in range(self.m):
                self.inputs_min[unit, i] = self.__input_minimization(unit, i)

            # Output Maximization for each desirable output
            for r in range(self.r):
                self.outputs_max[unit, r] = self.__output_maximization(unit, r)

            # Undesirable Output Minimization for each undesirable output
            for k in range(self.s):
                self.undesirable_outputs_min[unit, k] = self.__undesirable_output_minimization(unit, k)

            # Multi-objective Optimization
            self.beta_results[unit] = self.__multi_objective_optimization(unit)

            # Calculate individual efficiencies for each unit
            self.input_efficiency[unit] = self.calculate_input_efficiency(unit)
            self.output_efficiency[unit] = self.calculate_output_efficiency(unit)
            self.undesirable_output_efficiency[unit] = self.calculate_undesirable_output_efficiency(unit)

        # Calculate comprehensive efficiency for each unit
        self.comprehensive_efficiency = self.calculate_comprehensive_efficiency()

        # Present the results
        # Present the results
        print("Final comprehensive efficiencies for each unit:\n")
        print("---------------------------\n")

        R = pd.DataFrame([], columns=[
            "Unit",
            "Comprehensive Efficiency",
            "Input Efficiency",
            "Output Efficiency",
            "Undesirable Output Efficiency",
            "Key Drivers"
        ])

        for n in range(self.n):
            name = self.equipment_types[n]
            # Get inefficiency percentage breakdown
            ineff_percent = self.inefficiency_breakdown_percentages(n)
            # Build human-readable summary
            summary_parts = []
            for i, val in enumerate(ineff_percent['input_contribution_percent']):
                summary_parts.append(f"Input{i}: {val:.1f}%")
            for i, val in enumerate(ineff_percent['output_contribution_percent']):
                summary_parts.append(f"Output{i}: {val:.1f}%")
            for i, val in enumerate(ineff_percent['undesirable_contribution_percent']):
                summary_parts.append(f"Undesirable{i}: {val:.1f}%")
            # Get the most contributing inefficiency dimensions
            #driver_info = self.most_contributing_factors(n)
            
            # Create a human-readable summary
            driver_summary = "; ".join(summary_parts)
            # Append to results table
            row = pd.DataFrame([[
                name,
                self.comprehensive_efficiency[n],
                self.input_efficiency[n].tolist(),
                self.output_efficiency[n].tolist(),
                self.undesirable_output_efficiency[n].tolist(),
                driver_summary
            ]], columns=R.columns)

            R = pd.concat([R, row], ignore_index=True)

        R.sort_values(by=['Comprehensive Efficiency'], ascending=[False], inplace=True)
        print(R.to_string(index=False))
        print("---------------------------\n")

        #self.plot_variable_wise_inefficiency_breakdown()
        self.plot_efficiency_scores()  
        #self.plot_efficiency_scores(save_dir, label)   




class MEAVRS(object):
    def __init__(self, inputs, desirable_outputs, undesirable_outputs,equipment_types):
        """
        Initialize the MEA object with input data
        :param inputs: numpy array, input matrix n x m
        :param desirable_outputs: numpy array, output matrix n x r
        :param undesirable_outputs: numpy array, undesirable output matrix n x s
        :param equipment_types: list of equipment names
        """
        # Initialize input, output, and undesirable output data
        self.inputs = inputs
        self.desirable_outputs = desirable_outputs
        self.undesirable_outputs = undesirable_outputs
        self.equipment_types = equipment_types
        # Parameters
        self.n = inputs.shape[0]  # number of entities (observations)
        self.m = inputs.shape[1]  # number of inputs
        self.r = desirable_outputs.shape[1]  # number of desirable outputs
        self.s = undesirable_outputs.shape[1]  # number of undesirable outputs

        # Iterators
        self.unit_ = range(self.n)
        self.input_ = range(self.m)
        self.desirable_output_ = range(self.r)
        self.undesirable_output_ = range(self.s)

        # Result arrays
        self.input_efficiency = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)
        self.comprehensive_efficiency = np.zeros(self.n, dtype=float)

        # Optimization results
        self.inputs_min = np.zeros((self.n, self.m))
        self.outputs_max = np.zeros((self.n, self.r))
        self.undesirable_outputs_min = np.zeros((self.n, self.s))
        self.beta_results = np.zeros((self.n, self.m + self.r + self.s))
        self.names = []

    def __input_minimization(self, unit, d_target):
        """
        Minimize input i for unit while maintaining outputs (VRS model).
        Adds convexity constraint sum(lambda_j) = 1 for translation invariance.
        """
        # Objective function: minimize d_i0
        c = np.zeros(self.n + 1)
        c[0] = 1  # Coefficient for d_i0

        # Inequality constraints for inputs
        A_ub_input = np.zeros((self.m, self.n + 1))
        b_ub_input = np.zeros(self.m)
        for i in range(self.m):
            if i == d_target:
                A_ub_input[i, 0] = -1  # Coefficient for d_i0
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i] = 0
            else:
                A_ub_input[i, 1:] = self.inputs[:, i]
                b_ub_input[i] = self.inputs[unit, i]

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.hstack([np.zeros((self.r, 1)), -self.desirable_outputs.T])
        b_ub_desirable = -self.desirable_outputs[unit]

        # Combine inequality constraints
        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # Equality constraints: undesirable outputs and convexity constraint
        A_eq_undesirable = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq_undesirable = self.undesirable_outputs[unit]

        # Convexity constraint: sum(lambda_j) = 1
        A_eq_convexity = np.hstack([np.zeros((1, 1)), np.ones((1, self.n))])
        b_eq_convexity = np.array([1])

        # Combine equality constraints
        A_eq = np.vstack([A_eq_undesirable, A_eq_convexity])
        b_eq = np.hstack([b_eq_undesirable, b_eq_convexity])

        # Bounds: d_i0 >= 0, lambda_j >= 0
        x_bounds = [(0, None)] + [(0, None) for _ in range(self.n)]

        # Solve linear program
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')

        if result.success:
            return result.fun  # d_i0_star
        else:
            return None

    def get_input_minimization_results(self):
        return self.inputs_min

    def __output_maximization(self, unit, r_target):
        """
        Maximize desirable output r for unit (VRS model).
        Adds convexity constraint sum(lambda_j) = 1 for translation invariance.
        """
        # Objective function: maximize δ_r0 (minimize -δ_r0)
        c = np.zeros(self.n + 1)
        c[0] = -1  # Coefficient for δ_r0

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.zeros((self.r, self.n + 1))
        b_ub_desirable = np.zeros(self.r)
        A_ub_desirable[r_target, 0] = 1  # Coefficient for δ_r0
        A_ub_desirable[r_target, 1:] = -self.desirable_outputs[:, r_target]
        b_ub_desirable[r_target] = 0
        for r in range(self.r):
            if r != r_target:
                A_ub_desirable[r, 1:] = -self.desirable_outputs[:, r]
                b_ub_desirable[r] = -self.desirable_outputs[unit, r]

        # Inequality constraints for inputs
        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        # Combine inequality constraints
        A_ub = np.vstack([A_ub_desirable, A_ub_input])
        b_ub = np.hstack([b_ub_desirable, b_ub_input])

        # Equality constraints: undesirable outputs and convexity constraint
        A_eq_undesirable = np.hstack([np.zeros((self.s, 1)), self.undesirable_outputs.T])
        b_eq_undesirable = self.undesirable_outputs[unit]

        # Convexity constraint: sum(lambda_j) = 1
        A_eq_convexity = np.hstack([np.zeros((1, 1)), np.ones((1, self.n))])
        b_eq_convexity = np.array([1])

        # Combine equality constraints
        A_eq = np.vstack([A_eq_undesirable, A_eq_convexity])
        b_eq = np.hstack([b_eq_undesirable, b_eq_convexity])

        # Bounds: δ_r0 >= 0, lambda_j >= 0
        x_bounds = [(0, None)] + [(0, None) for _ in range(self.n)]

        # Solve linear program
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')
        if result.success:
            return -result.fun  # δ_r0_star
        else:
            return None

    def get_output_maximization_results(self):
        return self.outputs_max

    def __undesirable_output_minimization(self, unit, k_target):
        """
        Minimize undesirable output k for unit (VRS model).
        Adds convexity constraint sum(lambda_j) = 1 for translation invariance.
        """
        # Objective function: minimize φ_k0
        c = np.zeros(self.n + 1)
        c[0] = 1  # Coefficient for φ_k0

        # Equality constraints for undesirable outputs
        A_eq_undesirable = np.zeros((self.s, self.n + 1))
        b_eq_undesirable = np.zeros(self.s)
        for k in range(self.s):
            if k == k_target:
                A_eq_undesirable[k, 0] = -1  # Coefficient for φ_k0
                A_eq_undesirable[k, 1:] = self.undesirable_outputs[:, k]
                b_eq_undesirable[k] = 0
            else:
                A_eq_undesirable[k, 1:] = self.undesirable_outputs[:, k]
                b_eq_undesirable[k] = self.undesirable_outputs[unit, k]

        # Convexity constraint: sum(lambda_j) = 1
        A_eq_convexity = np.hstack([np.zeros((1, 1)), np.ones((1, self.n))])
        b_eq_convexity = np.array([1])

        # Combine equality constraints
        A_eq = np.vstack([A_eq_undesirable, A_eq_convexity])
        b_eq = np.hstack([b_eq_undesirable, b_eq_convexity])

        # Inequality constraints for inputs
        A_ub_input = np.hstack([np.zeros((self.m, 1)), self.inputs.T])
        b_ub_input = self.inputs[unit]

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.hstack([np.zeros((self.r, 1)), -self.desirable_outputs.T])
        b_ub_desirable = -self.desirable_outputs[unit]

        # Combine inequality constraints
        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])

        # Bounds: φ_k0 >= 0, lambda_j >= 0
        x_bounds = [(0, None)] + [(0, None) for _ in range(self.n)]

        # Solve linear program
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')
        if result.success:
            return result.fun  # φ_k0_star
        else:
            return None

    def get_undesirable_output_minimization_results(self):
        return self.undesirable_outputs_min

    def __multi_objective_optimization(self, unit):
        """
        Perform multi-objective optimization for a specific unit (VRS model).
        Corrected to maximize beta_i0 + beta_r0 + beta_k0 for one set of variables.
        Adds convexity constraint sum(lambda_j) = 1 for translation invariance.
        """
        d_star = self.inputs_min[unit]
        delta_star = self.outputs_max[unit]
        phi_star = self.undesirable_outputs_min[unit]

        # Objective function: maximize beta_i0 + beta_r0 + beta_k0 (minimize negative sum)
        c = np.concatenate(([0] * self.n, [-1] * (self.m + self.r + self.s)))

        # Inequality constraints for inputs
        A_ub_input = np.zeros((self.m, self.n + self.m + self.r + self.s))
        b_ub_input = np.zeros(self.m)
        for i in range(self.m):
            A_ub_input[i, :self.n] = self.inputs[:, i]
            A_ub_input[i, self.n + i] = self.inputs[unit, i] - d_star[i]
            b_ub_input[i] = self.inputs[unit, i]

        # Inequality constraints for desirable outputs
        A_ub_desirable = np.zeros((self.r, self.n + self.m + self.r + self.s))
        b_ub_desirable = np.zeros(self.r)
        for j in range(self.r):
            A_ub_desirable[j, :self.n] = -self.desirable_outputs[:, j]
            A_ub_desirable[j, self.n + self.m + j] = delta_star[j] - self.desirable_outputs[unit, j]
            b_ub_desirable[j] = -self.desirable_outputs[unit, j]

        # Equality constraints for undesirable outputs
        A_eq_undesirable = np.zeros((self.s, self.n + self.m + self.r + self.s))
        b_eq_undesirable = np.zeros(self.s)
        for k in range(self.s):
            A_eq_undesirable[k, :self.n] = self.undesirable_outputs[:, k]
            A_eq_undesirable[k, self.n + self.m + self.r + k] = self.undesirable_outputs[unit, k] - phi_star[k]
            b_eq_undesirable[k] = self.undesirable_outputs[unit, k]

        # Convexity constraint: sum(lambda_j) = 1
        A_eq_convexity = np.zeros((1, self.n + self.m + self.r + self.s))
        A_eq_convexity[0, :self.n] = 1
        b_eq_convexity = np.array([1])

        # Combine constraints
        A_ub = np.vstack([A_ub_input, A_ub_desirable])
        b_ub = np.hstack([b_ub_input, b_ub_desirable])
        A_eq = np.vstack([A_eq_undesirable, A_eq_convexity])
        b_eq = np.hstack([b_eq_undesirable, b_eq_convexity])

        # Bounds: lambda_j >= 0, beta in [0, 1]
        x_bounds = [(0, None) for _ in range(self.n)] + [(0, 1) for _ in range(self.m + self.r + self.s)]

        # Solve linear program
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')
        if result.success:
            return result.x[self.n:]  # beta values
        else:
            return None

    def get_multi_objective_optimization(self):
        return self.beta_results

    def calculate_input_efficiency(self, unit):
        x0 = self.inputs[unit]
        d_i0_star = self.inputs_min[unit]
        beta_i0_star = self.beta_results[unit, :self.m]
        theta_i = (x0 - beta_i0_star * (x0 - d_i0_star)) / x0
        return theta_i

    def calculate_output_efficiency(self, unit):
        y0 = self.desirable_outputs[unit]
        delta_r0_star = self.outputs_max[unit]
        beta_r0_star = self.beta_results[unit, self.m:self.m + self.r]
        theta_r = y0 / (y0 + beta_r0_star * (delta_r0_star - y0))
        return theta_r

    def calculate_undesirable_output_efficiency(self, unit):
        c0 = self.undesirable_outputs[unit]
        phi_k0_star = self.undesirable_outputs_min[unit]
        beta_k0_star = self.beta_results[unit, self.m + self.r:self.m + self.r + self.s]
        theta_k = (c0 - beta_k0_star * (c0 - phi_k0_star)) / c0
        return theta_k

    def calculate_comprehensive_efficiency(self):
        comprehensive_efficiency = np.zeros(self.n)
        for unit in range(self.n):
            beta_i0 = self.beta_results[unit, :self.m]
            beta_r0 = self.beta_results[unit, self.m:self.m + self.r]
            beta_k0 = self.beta_results[unit, self.m + self.r:self.m + self.r + self.s]
            numerator = 1 - ((1 / self.m) * np.sum(beta_i0 * (self.inputs[unit] - self.inputs_min[unit]) / self.inputs[unit]))
            denominator = 1 + ((1 / (self.r + self.s)) * (
                np.sum(beta_r0 * (self.outputs_max[unit] - self.desirable_outputs[unit]) / self.desirable_outputs[unit]) +
                np.sum(beta_k0 * (self.undesirable_outputs[unit] - self.undesirable_outputs_min[unit]) / self.undesirable_outputs[unit])
            ))
            comprehensive_efficiency[unit] = numerator / denominator
        self.comprehensive_efficiency = comprehensive_efficiency
        return comprehensive_efficiency

    def inefficiency_breakdown_percentages(self, unit):
        input_ineff = 1 - self.input_efficiency[unit]
        output_ineff = 1 - self.output_efficiency[unit]
        undesir_ineff = 1 - self.undesirable_output_efficiency[unit]
        input_contrib = input_ineff * 100 if input_ineff.sum() > 0 else np.zeros_like(input_ineff)
        output_contrib = output_ineff * 100 if output_ineff.sum() > 0 else np.zeros_like(output_ineff)
        undesir_contrib = undesir_ineff * 100 if undesir_ineff.sum() > 0 else np.zeros_like(undesir_ineff)
        return {
            "input_contribution_percent": input_contrib,
            "output_contribution_percent": output_contrib,
            "undesirable_contribution_percent": undesir_contrib
        }

    def plot_efficiency_scores(self, save_dir='.', label=''):
        equipment_names = self.equipment_types
        ind = np.arange(self.n)
        width = 0.35

        plt.figure(figsize=(12, 6))
        plt.bar(ind, self.comprehensive_efficiency, width, color='blue', label='Comprehensive Efficiency')
        plt.xlabel('Equipment')
        plt.ylabel('Comprehensive Efficiency Score')
        plt.title('Comprehensive Efficiency Scores by Equipment')
        plt.xticks(ind, equipment_names, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'comprehensive_efficiency_{label}.png'), 
            bbox_inches='tight')

        plt.figure(figsize=(12, 6))
        for i in range(self.m):
            plt.bar(ind + i * width / self.m, self.input_efficiency[:, i], width / self.m, label=f'Input {i} Efficiency')
        plt.xlabel('Equipment')
        plt.ylabel('Input Efficiency Score')
        plt.title('Input Efficiency Scores by Equipment')
        plt.xticks(ind, equipment_names, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        plt.close()

        plt.figure(figsize=(12, 6))
        for r in range(self.r):
            plt.bar(ind + r * width / self.r, self.output_efficiency[:, r], width / self.r, label=f'Output {r} Efficiency')
        plt.xlabel('Equipment')
        plt.ylabel('Output Efficiency Score')
        plt.title('Output Efficiency Scores by Equipment')
        plt.xticks(ind, equipment_names, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        plt.close()

    def plot_variable_wise_inefficiency_breakdown(self):
        equipment_names = self.equipment_types
        ineff_breakdowns = [self.inefficiency_breakdown_percentages(i) for i in self.unit_]
        labels = ["Operation Duration", "Energy Consumption", "Cargo Handled", "CO₂ Emission"]
        colors = ['red', 'green', 'goldenrod', 'orange']
        n = self.n
        ind = np.arange(n)
        width = 0.7
        fig, ax = plt.subplots(figsize=(16, 8))
        input_0 = [bd['input_contribution_percent'][0] for bd in ineff_breakdowns]
        input_1 = [bd['input_contribution_percent'][1] for bd in ineff_breakdowns]
        output_0 = [bd['output_contribution_percent'][0] for bd in ineff_breakdowns]
        undesir_0 = [bd['undesirable_contribution_percent'][0] for bd in ineff_breakdowns]
        bottom = np.zeros(n)
        for data, label, color in zip([input_0, input_1, output_0, undesir_0], labels, colors):
            ax.bar(ind, data, width, bottom=bottom, label=label, color=color)
            bottom = np.array(bottom) + np.array(data)
        ax.set_ylabel('Percent Contribution to Total Inefficiency')
        ax.set_title('Variable-wise Inefficiency Contribution by Equipment')
        ax.set_xticks(ind)
        ax.set_xticklabels(equipment_names, rotation=45, ha='right')
        ax.legend()
        plt.tight_layout()
        plt.close()

    def get_comprehensive_efficiency_results(self):
        return self.comprehensive_efficiency

    def fit(self):
        self.beta_results = np.zeros((self.n, self.m + self.r + self.s))
        self.inputs_min = np.zeros((self.n, self.m))
        self.outputs_max = np.zeros((self.n, self.r))
        self.undesirable_outputs_min = np.zeros((self.n, self.s))
        self.input_efficiency = np.zeros((self.n, self.m), dtype=float)
        self.output_efficiency = np.zeros((self.n, self.r), dtype=float)
        self.undesirable_output_efficiency = np.zeros((self.n, self.s), dtype=float)

        for unit in self.unit_:
            for i in range(self.m):
                self.inputs_min[unit, i] = self.__input_minimization(unit, i)
            for r in range(self.r):
                self.outputs_max[unit, r] = self.__output_maximization(unit, r)
            for k in range(self.s):
                self.undesirable_outputs_min[unit, k] = self.__undesirable_output_minimization(unit, k)
            self.beta_results[unit] = self.__multi_objective_optimization(unit)
            self.input_efficiency[unit] = self.calculate_input_efficiency(unit)
            self.output_efficiency[unit] = self.calculate_output_efficiency(unit)
            self.undesirable_output_efficiency[unit] = self.calculate_undesirable_output_efficiency(unit)

        self.comprehensive_efficiency = self.calculate_comprehensive_efficiency()

        print("Final comprehensive efficiencies for each unit:\n")
        print("---------------------------\n")
        R = pd.DataFrame([], columns=[
            "Unit",
            "Comprehensive Efficiency",
            "Input Efficiency",
            "Output Efficiency",
            "Undesirable Output Efficiency",
            "Key Drivers"
        ])
        for n in range(self.n):
            name = self.equipment_types[n]
            ineff_percent = self.inefficiency_breakdown_percentages(n)
            summary_parts = []
            for i, val in enumerate(ineff_percent['input_contribution_percent']):
                summary_parts.append(f"Input{i}: {val:.1f}%")
            for i, val in enumerate(ineff_percent['output_contribution_percent']):
                summary_parts.append(f"Output{i}: {val:.1f}%")
            for i, val in enumerate(ineff_percent['undesirable_contribution_percent']):
                summary_parts.append(f"Undesirable{i}: {val:.1f}%")
            driver_summary = "; ".join(summary_parts)
            row = pd.DataFrame([[
                name,
                self.comprehensive_efficiency[n],
                self.input_efficiency[n].tolist(),
                self.output_efficiency[n].tolist(),
                self.undesirable_output_efficiency[n].tolist(),
                driver_summary
            ]], columns=R.columns)
            R = pd.concat([R, row], ignore_index=True)
        R.sort_values(by=['Comprehensive Efficiency'], ascending=[False], inplace=True)
        print(R.to_string(index=False))
        print("---------------------------\n")
        self.plot_efficiency_scores()