import numpy as np
import pandas as pd


def prepare_mea_data(df, cfg):
    """
    Loads and prepares one year's data driven entirely by config.yaml entries.

    Parameters
    ----------
    df  : pd.DataFrame — the raw Excel data for one year
    cfg : dict         — the full config dict (loaded from config.yaml)

    Returns
    -------
    inputs              : np.array [n_dmus, m]   — normalized if config says so
    desirable_outputs   : np.array [n_dmus, r]   — normalized if config says so
    undesirable_outputs : np.array [n_dmus, s]   — normalized if config says so
    equipment_types     : np.array [n_dmus]      — DMU names
    raw                 : dict                   — raw (un-normalized) arrays,
                                                   kept for reference/logging
    """
    col_cfg   = cfg['data']['columns']
    agg       = cfg['data'].get('aggregation', 'sum')
    normalize = cfg['data'].get('normalize', True)

    dmu_col          = col_cfg['dmu_id']
    input_cols       = col_cfg['inputs']
    desirable_cols   = col_cfg['desirable_outputs']
    undesirable_cols = col_cfg['undesirable_outputs']

    equipment_types = df[dmu_col].unique()
    n = len(equipment_types)
    m = len(input_cols)
    r = len(desirable_cols)
    s = len(undesirable_cols)

    inputs_raw              = np.zeros((n, m))
    desirable_outputs_raw   = np.zeros((n, r))
    undesirable_outputs_raw = np.zeros((n, s))

    for i, eq in enumerate(equipment_types):
        eq_data = df[df[dmu_col] == eq]
        agg_fn  = eq_data.sum() if agg == 'sum' else eq_data.mean()

        for j, col in enumerate(input_cols):
            inputs_raw[i, j] = agg_fn[col]
        for j, col in enumerate(desirable_cols):
            desirable_outputs_raw[i, j] = agg_fn[col]
        for j, col in enumerate(undesirable_cols):
            undesirable_outputs_raw[i, j] = agg_fn[col]

    # ── Normalization ─────────────────────────────────────────────────────────
    if normalize:
        inputs_max              = np.max(inputs_raw,              axis=0)
        desirable_max           = np.max(desirable_outputs_raw,   axis=0)
        undesirable_max         = np.max(undesirable_outputs_raw, axis=0)

        # Avoid division by zero for any column that is all zeros
        inputs_max              = np.where(inputs_max == 0,       1, inputs_max)
        desirable_max           = np.where(desirable_max == 0,    1, desirable_max)
        undesirable_max         = np.where(undesirable_max == 0,  1, undesirable_max)

        inputs              = inputs_raw              / inputs_max
        desirable_outputs   = desirable_outputs_raw   / desirable_max
        undesirable_outputs = undesirable_outputs_raw / undesirable_max
    else:
        inputs              = inputs_raw.copy()
        desirable_outputs   = desirable_outputs_raw.copy()
        undesirable_outputs = undesirable_outputs_raw.copy()

    # Keep raw arrays accessible for logging or AMNN label generation
    raw = {
        'inputs':              inputs_raw,
        'desirable_outputs':   desirable_outputs_raw,
        'undesirable_outputs': undesirable_outputs_raw,
    }

    return inputs, desirable_outputs, undesirable_outputs, equipment_types, raw