import os
import time
import yaml
import numpy as np
import pandas as pd
from src.data_loader import prepare_mea_data
from src.linear_mea import MEACRS, MEAVRS
from src.nonlinear_mea import NMEACRS, NMEAVRS, fit_sigmoid_for_year
from src.dl_mea import DLMEACRS, DLMEAVRS, train_dl_frontier
from src.amnn_mea import AMNNScorer, load_all_amnn_models


# ── Resolve all paths relative to this file ───────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))

# ── Load config ───────────────────────────────────────────────────────────────
cfg_path = os.path.join(BASE_DIR, 'config', 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

# ── Output directories (from config) ──────────────────────────────────────────
RESULTS_DIR = os.path.join(BASE_DIR, os.path.dirname(cfg['output']['results_path']))
PLOTS_DIR   = os.path.join(BASE_DIR, cfg['output']['plots_path'])
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)

# ── Column name lists (from config) ───────────────────────────────────────────
INPUT_COLS           = cfg['data']['columns']['inputs']
DESIRABLE_OUT_COLS   = cfg['data']['columns']['desirable_outputs']
UNDESIRABLE_OUT_COLS = cfg['data']['columns']['undesirable_outputs']

# ── Build year → file path map (from config) ──────────────────────────────────
years = {
    int(yr): os.path.join(BASE_DIR, cfg['data']['base_path'], fname)
    for yr, fname in cfg['data']['files'].items()
}

# ── Variant flags (from config) ───────────────────────────────────────────────
run_linear    = cfg['variants']['linear_mea']['enabled']
run_nonlinear = cfg['variants']['nonlinear_mea']['enabled']
run_dl = cfg['variants']['dl_mea']['enabled']
dl_cfg = cfg['variants']['dl_mea']['model']   # the model sub‑dict

# sigmoid sub-config
sig_cfg = cfg['variants']['nonlinear_mea']['sigmoid']

# ── Run all years ──────────────────────────────────────────────────────────────
all_results = {}
excel_rows  = []

run_amnn       = cfg['variants']['amnn']['enabled']
amnn_cfg       = cfg['variants']['amnn']
amnn_candidates = None

if run_amnn:
    print("\nLoading all AMNN candidate models (once, shared across all years)...")
    amnn_candidates = load_all_amnn_models(
        model_dir = amnn_cfg['model_dir'],
        n_folds   = amnn_cfg.get('n_folds', 5),
        input_dim = amnn_cfg.get('input_dim', 14),
    )


for year, path in years.items():
    print(f"\n{'='*50}\n  YEAR {year}\n{'='*50}")

    df = pd.read_excel(path)

    # prepare_mea_data now normalizes internally based on config
    inputs, desirable_outputs, undesirable_outputs, equipment_types, raw = \
        prepare_mea_data(df, cfg)

    print(f"  DMUs: {len(equipment_types)} | "
          f"Normalized: {cfg['data']['normalize']} | "
          f"Inputs shape: {inputs.shape}")

    # ── LINEAR MEA ─────────────────────────────────────────────────────────────
    crs_time = vrs_time = None

    if run_linear:
        print("  Running Linear MEA — CRS...")
        mea_crs = MEACRS(inputs, desirable_outputs, undesirable_outputs, equipment_types)
        t0 = time.perf_counter()
        mea_crs.fit()
        crs_time = round(time.perf_counter() - t0, 4)
        print(f"  CRS done in {crs_time}s")

        print("  Running Linear MEA — VRS...")
        mea_vrs = MEAVRS(inputs, desirable_outputs, undesirable_outputs, equipment_types)
        t0 = time.perf_counter()
        mea_vrs.fit()
        vrs_time = round(time.perf_counter() - t0, 4)
        print(f"  VRS done in {vrs_time}s")

        mea_crs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_LinearCRS')
        mea_vrs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_LinearVRS')

    # ── NON-LINEAR MEA ─────────────────────────────────────────────────────────
    ncrs_time = nvrs_time = None
    sigmoid_log = None

    if run_nonlinear:
        print(f"  Fitting sigmoid for year {year}...")
        # Pass sigmoid config so fit_sigmoid_for_year respects p0, maxfev, min_dmu
        f_functions, g_functions, sigmoid_params = fit_sigmoid_for_year(
            inputs, desirable_outputs, sig_cfg)

        sigmoid_log = (
            {'L': round(sigmoid_params[0], 6),
             'k': round(sigmoid_params[1], 6),
             'x0': round(sigmoid_params[2], 6)}
            if sigmoid_params else 'linear_fallback'
        )

        print("  Running Non-linear MEA — CRS...")
        nmea_crs = NMEACRS(inputs, desirable_outputs, undesirable_outputs,
                           equipment_types, f_functions, g_functions)
        t0 = time.perf_counter()
        nmea_crs.fit()
        ncrs_time = round(time.perf_counter() - t0, 4)
        print(f"  Non-linear CRS done in {ncrs_time}s")

        print("  Running Non-linear MEA — VRS...")
        nmea_vrs = NMEAVRS(inputs, desirable_outputs, undesirable_outputs,
                           equipment_types, f_functions, g_functions)
        t0 = time.perf_counter()
        nmea_vrs.fit()
        nvrs_time = round(time.perf_counter() - t0, 4)
        print(f"  Non-linear VRS done in {nvrs_time}s")

        nmea_crs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_NonLinearCRS')
        nmea_vrs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_NonLinearVRS')
    
    # ── DL-ENHANCED MEA (Deep Learning frontier) ───────────────────────────────
    dlcrs_time = dlvrs_time = None
    dl_train_time = None
    if run_dl:
            print("  Training DL frontier model for this year...")
            t_train_start = time.perf_counter()
            dl_frontier = train_dl_frontier(inputs, desirable_outputs, dl_cfg)
            dl_train_time = round(time.perf_counter() - t_train_start, 4)
            print(f"  DL frontier training done in {dl_train_time}s")

            print("  Running DL-Enhanced MEA — CRS...")
            dl_crs = DLMEACRS(inputs, desirable_outputs, undesirable_outputs,
                            equipment_types, dl_frontier)
            t0 = time.perf_counter()
            dl_crs.fit()
            dlcrs_time = round(time.perf_counter() - t0, 4)
            print(f"  DL-CRS done in {dlcrs_time}s")

            print("  Running DL-Enhanced MEA — VRS...")
            dl_vrs = DLMEAVRS(inputs, desirable_outputs, undesirable_outputs,
                            equipment_types, dl_frontier)
            t0 = time.perf_counter()
            dl_vrs.fit()
            dlvrs_time = round(time.perf_counter() - t0, 4)
            print(f"  DL-VRS done in {dlvrs_time}s")

            dl_crs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_DLCRS')
            dl_vrs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_DLVRS')
    #if run_dl:
    #    print("  Training DL frontier model for this year...")
    #    t_train_start = time.perf_counter()
    #    learned_functions, scaler_x, scalers_y = train_dl_frontier(
    #        inputs, desirable_outputs, dl_cfg
    #    )
    #    dl_train_time = round(time.perf_counter() - t_train_start, 4)
    #    print(f"  DL frontier training done in {dl_train_time}s")
#
#        print("  Running DL-Enhanced MEA — CRS...")
#        dl_crs = DLMEACRS(inputs, desirable_outputs, undesirable_outputs,
#                          equipment_types, learned_functions)
#        t0 = time.perf_counter()
#        dl_crs.fit()
#        dlcrs_time = round(time.perf_counter() - t0, 4)
#        print(f"  DL-CRS done in {dlcrs_time}s")
#
#        print("  Running DL-Enhanced MEA — VRS...")
#        dl_vrs = DLMEAVRS(inputs, desirable_outputs, undesirable_outputs,
#                          equipment_types, learned_functions)
#        t0 = time.perf_counter()
#        dl_vrs.fit()
#        dlvrs_time = round(time.perf_counter() - t0, 4)
#        print(f"  DL-VRS done in {dlvrs_time}s")
#
#        dl_crs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_DLCRS')
#        dl_vrs.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_DLVRS')
            
    amnn_time = None
    if run_amnn:
        print("  Running AMNN MEA...")
        amnn_scorer = AMNNScorer(amnn_candidates, equipment_types)
        t0 = time.perf_counter()

        # Linear CRS comprehensive scores as reference 
        ref_ce = mea_crs.comprehensive_efficiency if run_linear else None
        amnn_scorer.predict(inputs, desirable_outputs, undesirable_outputs,
                            reference_ce=ref_ce)
        amnn_time = round(time.perf_counter() - t0, 4)
        print(f"  AMNN done in {amnn_time}s  "
              f"(selected: {amnn_scorer.selected_source})")
        amnn_scorer.plot_efficiency_scores(save_dir=PLOTS_DIR, label=f'{year}_AMNN')

    # ── Build per-DMU results ──────────────────────────────────────────────────
    dmu_results = {}
    for idx, eq in enumerate(equipment_types):
        eq_name = str(eq)
        dmu_entry = {}

        if run_linear:
            dmu_entry['linear_MEA'] = {
                'CRS': {
                    'comprehensive_efficiency': round(float(mea_crs.comprehensive_efficiency[idx]), 6),
                    'input_efficiency': {
                        INPUT_COLS[i]: round(float(mea_crs.input_efficiency[idx, i]), 6)
                        for i in range(len(INPUT_COLS))},
                    'output_efficiency': {
                        DESIRABLE_OUT_COLS[r]: round(float(mea_crs.output_efficiency[idx, r]), 6)
                        for r in range(len(DESIRABLE_OUT_COLS))},
                    'undesirable_output_efficiency': {
                        UNDESIRABLE_OUT_COLS[k]: round(float(mea_crs.undesirable_output_efficiency[idx, k]), 6)
                        for k in range(len(UNDESIRABLE_OUT_COLS))},
                },
                'VRS': {
                    'comprehensive_efficiency': round(float(mea_vrs.comprehensive_efficiency[idx]), 6),
                    'input_efficiency': {
                        INPUT_COLS[i]: round(float(mea_vrs.input_efficiency[idx, i]), 6)
                        for i in range(len(INPUT_COLS))},
                    'output_efficiency': {
                        DESIRABLE_OUT_COLS[r]: round(float(mea_vrs.output_efficiency[idx, r]), 6)
                        for r in range(len(DESIRABLE_OUT_COLS))},
                    'undesirable_output_efficiency': {
                        UNDESIRABLE_OUT_COLS[k]: round(float(mea_vrs.undesirable_output_efficiency[idx, k]), 6)
                        for k in range(len(UNDESIRABLE_OUT_COLS))},
                },
            }

        if run_nonlinear:
            dmu_entry['nonlinear_MEA'] = {
                'sigmoid_params': sigmoid_log,
                'CRS': {
                    'comprehensive_efficiency': round(float(nmea_crs.comprehensive_efficiency[idx]), 6),
                    'input_efficiency': {
                        INPUT_COLS[i]: round(float(nmea_crs.input_efficiency[idx, i]), 6)
                        for i in range(len(INPUT_COLS))},
                    'output_efficiency': {
                        DESIRABLE_OUT_COLS[r]: round(float(nmea_crs.output_efficiency[idx, r]), 6)
                        for r in range(len(DESIRABLE_OUT_COLS))},
                    'undesirable_output_efficiency': {
                        UNDESIRABLE_OUT_COLS[k]: round(float(nmea_crs.undesirable_output_efficiency[idx, k]), 6)
                        for k in range(len(UNDESIRABLE_OUT_COLS))},
                },
                'VRS': {
                    'comprehensive_efficiency': round(float(nmea_vrs.comprehensive_efficiency[idx]), 6),
                    'input_efficiency': {
                        INPUT_COLS[i]: round(float(nmea_vrs.input_efficiency[idx, i]), 6)
                        for i in range(len(INPUT_COLS))},
                    'output_efficiency': {
                        DESIRABLE_OUT_COLS[r]: round(float(nmea_vrs.output_efficiency[idx, r]), 6)
                        for r in range(len(DESIRABLE_OUT_COLS))},
                    'undesirable_output_efficiency': {
                        UNDESIRABLE_OUT_COLS[k]: round(float(nmea_vrs.undesirable_output_efficiency[idx, k]), 6)
                        for k in range(len(UNDESIRABLE_OUT_COLS))},
                },
            }
        if run_dl:
            dmu_entry['dl_MEA'] = {
                'CRS': {
                    'comprehensive_efficiency': round(float(dl_crs.comprehensive_efficiency[idx]), 6),
                    'input_efficiency': {
                        INPUT_COLS[i]: round(float(dl_crs.input_efficiency[idx, i]), 6)
                        for i in range(len(INPUT_COLS))},
                    'output_efficiency': {
                        DESIRABLE_OUT_COLS[r]: round(float(dl_crs.output_efficiency[idx, r]), 6)
                        for r in range(len(DESIRABLE_OUT_COLS))},
                    'undesirable_output_efficiency': {
                        UNDESIRABLE_OUT_COLS[k]: round(float(dl_crs.undesirable_output_efficiency[idx, k]), 6)
                        for k in range(len(UNDESIRABLE_OUT_COLS))},
                },
                'VRS': {
                    'comprehensive_efficiency': round(float(dl_vrs.comprehensive_efficiency[idx]), 6),
                    'input_efficiency': {
                        INPUT_COLS[i]: round(float(dl_vrs.input_efficiency[idx, i]), 6)
                        for i in range(len(INPUT_COLS))},
                    'output_efficiency': {
                        DESIRABLE_OUT_COLS[r]: round(float(dl_vrs.output_efficiency[idx, r]), 6)
                        for r in range(len(DESIRABLE_OUT_COLS))},
                    'undesirable_output_efficiency': {
                        UNDESIRABLE_OUT_COLS[k]: round(float(dl_vrs.undesirable_output_efficiency[idx, k]), 6)
                        for k in range(len(UNDESIRABLE_OUT_COLS))},
                },
            }

        if run_amnn:
            dmu_entry['amnn_MEA'] = {
                'selected_model':           amnn_scorer.selected_source,
                'comprehensive_efficiency': round(float(amnn_scorer.comprehensive_efficiency[idx]), 6),
                'input_efficiency': {
                    INPUT_COLS[i]: round(float(amnn_scorer.input_efficiency[idx, i]), 6)
                    for i in range(len(INPUT_COLS))},
                'output_efficiency': {
                    DESIRABLE_OUT_COLS[r]: round(float(amnn_scorer.output_efficiency[idx, r]), 6)
                    for r in range(len(DESIRABLE_OUT_COLS))},
                'undesirable_output_efficiency': 'not_predicted',
                'abs_error_vs_nonlinear_crs': (
                    round(float(amnn_scorer.accuracy_report['per_dmu'][idx]['Abs_Error']), 6)
                    if amnn_scorer.accuracy_report and 'per_dmu' in amnn_scorer.accuracy_report
                    else None),
            }

        # ── Flat Excel row ─────────────────────────────────────────────────────
        row = {'Year': year, 'DMU': eq_name}

        if run_linear:
            row.update({
                'LinearCRS_CPU_time_s':          crs_time,
                'LinearVRS_CPU_time_s':          vrs_time,
                'LinearCRS_Comprehensive':       round(float(mea_crs.comprehensive_efficiency[idx]), 6),
                'LinearCRS_Input_OperationDur':  round(float(mea_crs.input_efficiency[idx, 0]), 6),
                'LinearCRS_Input_EnergyConsump': round(float(mea_crs.input_efficiency[idx, 1]), 6),
                'LinearCRS_Output_Cargo':        round(float(mea_crs.output_efficiency[idx, 0]), 6),
                'LinearCRS_Undesirable_CO2':     round(float(mea_crs.undesirable_output_efficiency[idx, 0]), 6),
                'LinearVRS_Comprehensive':       round(float(mea_vrs.comprehensive_efficiency[idx]), 6),
                'LinearVRS_Input_OperationDur':  round(float(mea_vrs.input_efficiency[idx, 0]), 6),
                'LinearVRS_Input_EnergyConsump': round(float(mea_vrs.input_efficiency[idx, 1]), 6),
                'LinearVRS_Output_Cargo':        round(float(mea_vrs.output_efficiency[idx, 0]), 6),
                'LinearVRS_Undesirable_CO2':     round(float(mea_vrs.undesirable_output_efficiency[idx, 0]), 6),
            })

        if run_nonlinear:
            row.update({
                'NonLinearCRS_CPU_time_s':          ncrs_time,
                'NonLinearVRS_CPU_time_s':          nvrs_time,
                'NonLinearCRS_Comprehensive':       round(float(nmea_crs.comprehensive_efficiency[idx]), 6),
                'NonLinearCRS_Input_OperationDur':  round(float(nmea_crs.input_efficiency[idx, 0]), 6),
                'NonLinearCRS_Input_EnergyConsump': round(float(nmea_crs.input_efficiency[idx, 1]), 6),
                'NonLinearCRS_Output_Cargo':        round(float(nmea_crs.output_efficiency[idx, 0]), 6),
                'NonLinearCRS_Undesirable_CO2':     round(float(nmea_crs.undesirable_output_efficiency[idx, 0]), 6),
                'NonLinearVRS_Comprehensive':       round(float(nmea_vrs.comprehensive_efficiency[idx]), 6),
                'NonLinearVRS_Input_OperationDur':  round(float(nmea_vrs.input_efficiency[idx, 0]), 6),
                'NonLinearVRS_Input_EnergyConsump': round(float(nmea_vrs.input_efficiency[idx, 1]), 6),
                'NonLinearVRS_Output_Cargo':        round(float(nmea_vrs.output_efficiency[idx, 0]), 6),
                'NonLinearVRS_Undesirable_CO2':     round(float(nmea_vrs.undesirable_output_efficiency[idx, 0]), 6),
            })
        if run_dl:
            row.update({
                'DLCRS_CPU_time_s':          dlcrs_time,
                'DLVRS_CPU_time_s':          dlvrs_time,
                'DL_Train_time_s':           dl_train_time,
                'DLCRS_Comprehensive':       round(float(dl_crs.comprehensive_efficiency[idx]), 6),
                'DLCRS_Input_OperationDur':  round(float(dl_crs.input_efficiency[idx, 0]), 6),
                'DLCRS_Input_EnergyConsump': round(float(dl_crs.input_efficiency[idx, 1]), 6),
                'DLCRS_Output_Cargo':        round(float(dl_crs.output_efficiency[idx, 0]), 6),
                'DLCRS_Undesirable_CO2':     round(float(dl_crs.undesirable_output_efficiency[idx, 0]), 6),
                'DLVRS_Comprehensive':       round(float(dl_vrs.comprehensive_efficiency[idx]), 6),
                'DLVRS_Input_OperationDur':  round(float(dl_vrs.input_efficiency[idx, 0]), 6),
                'DLVRS_Input_EnergyConsump': round(float(dl_vrs.input_efficiency[idx, 1]), 6),
                'DLVRS_Output_Cargo':        round(float(dl_vrs.output_efficiency[idx, 0]), 6),
                'DLVRS_Undesirable_CO2':     round(float(dl_vrs.undesirable_output_efficiency[idx, 0]), 6),
            })
        if run_amnn:
            row.update({
                'AMNN_CPU_time_s':          amnn_time,
                'AMNN_selected_model':      amnn_scorer.selected_source,
                'AMNN_Comprehensive':       round(float(amnn_scorer.comprehensive_efficiency[idx]), 6),
                'AMNN_Input_OperationDur':  round(float(amnn_scorer.input_efficiency[idx, 0]), 6),
                'AMNN_Input_EnergyConsump': round(float(amnn_scorer.input_efficiency[idx, 1]), 6),
                'AMNN_Output_Cargo':        round(float(amnn_scorer.output_efficiency[idx, 0]), 6),
                'AMNN_AbsError_vs_NL_CRS':  (
                    round(float(amnn_scorer.accuracy_report['per_dmu'][idx]['Abs_Error']), 6)
                    if amnn_scorer.accuracy_report and 'per_dmu' in amnn_scorer.accuracy_report
                    else None),
            })
        excel_rows.append(row)  

    all_results[int(year)] = {
        'cpu_time_seconds': {
            'LinearCRS':    crs_time,
            'LinearVRS':    vrs_time,
            'NonLinearCRS': ncrs_time,
            'NonLinearVRS': nvrs_time,
            'DLCRS':        dlcrs_time,
            'DLVRS':        dlvrs_time,
            'AMNN': amnn_time,
            'DL_Train':     dl_train_time,
        },
        'sigmoid_params': sigmoid_log,
        'DMUs': dmu_results,
    }
    print(f"  Year {year} complete — {len(equipment_types)} DMUs.")

# ── Save YAML ──────────────────────────────────────────────────────────────────
yaml_path = os.path.join(BASE_DIR, cfg['output']['results_path'])
with open(yaml_path, 'w') as f:
    yaml.dump(all_results, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
print(f"\n  YAML saved  → {yaml_path}")

# ── Save Excel ─────────────────────────────────────────────────────────────────
excel_path = os.path.join(BASE_DIR, cfg['output']['excel_path'])
df_results = pd.DataFrame(excel_rows)

with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    df_results.to_excel(writer, sheet_name='All_Results', index=False)
    for yr in years.keys():
        df_year = df_results[df_results['Year'] == yr]
        df_year.to_excel(writer, sheet_name=str(yr), index=False)

print(f"  Excel saved → {excel_path}")
print(f"\n{'='*50}\n  ALL DONE\n{'='*50}\n")