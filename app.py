import streamlit as st
import pandas as pd
import numpy as np
import io

# Page Config
st.set_page_config(
    page_title="Inventory Valuator Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #94a3b8;
        margin-bottom: 2rem;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.2);
        opacity: 0.9;
    }
    
    .upload-container {
        border: 2px dashed #334155;
        border-radius: 20px;
        padding: 3rem;
        text-align: center;
        background: rgba(30, 41, 59, 0.5);
        backdrop-filter: blur(10px);
        transition: border-color 0.3s ease;
    }
    
    .upload-container:hover {
        border-color: #60a5fa;
    }
    
    .status-card {
        padding: 1.5rem;
        border-radius: 16px;
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
        margin-bottom: 1rem;
    }
    
    /* Stats grid */
    .stats-container {
        display: flex;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    
    .stat-box {
        flex: 1;
        padding: 1.5rem;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #60a5fa;
    }
    
    .stat-label {
        font-size: 0.875rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .info-box {
        background: rgba(96, 165, 250, 0.1);
        border: 1px solid rgba(96, 165, 250, 0.3);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 1rem;
        font-size: 0.9rem;
        color: #93c5fd;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  CORE VALIDATION FUNCTION
# ─────────────────────────────────────────────

PHY_GAP_CANDIDATES = [
    'PhysicalGap_Qty', 'PhyGap_Qty', 'Phy_Gap_Qty',
    'Physical_Gap_Qty', 'PhysicalGap', 'PhyGap', 'Physical_Gap',
    'PhyiscalGap_Qty', '_PhyiscalGap_Qty', 'Phyiscal_Gap_Qty',
    'PhyiscalGap', 'Physical_Gap',
]


def _detect_phy_gap_col(df: pd.DataFrame, phy_gap_col_override: str):
    if phy_gap_col_override and phy_gap_col_override.strip():
        override = phy_gap_col_override.strip()
        if override in df.columns:
            return override
        return next((c for c in PHY_GAP_CANDIDATES if c in df.columns), None)
    return next((c for c in PHY_GAP_CANDIDATES if c in df.columns), None)


def validate_inventory(
    curr_df: pd.DataFrame,
    key_col: str,
    tolerance: float = 1.0,
    phy_gap_col_override: str = '',
    prev_df: pd.DataFrame = None,
    single_file_mode: bool = False,
) -> pd.DataFrame:
    """
    Validates inventory calculations using vectorized operations.

    Modes:
      Cross-month (single_file_mode=False): join curr to prev file; Logics 1–3 apply.
      Single-file (single_file_mode=True): Prev_* columns are taken from the same row
        in the uploaded file; no cross-file join.

    Final_Status uses value formulas only (v1–v4).
    Informational only: Opening_Qty_Status, Opening_Rate_Status, Issued_Value_Status.
    """
    TOLERANCE = tolerance
    COMBO_COL = 'Combination'

    curr_df = curr_df.copy()
    if key_col in curr_df.columns:
        curr_df[key_col] = curr_df[key_col].astype(str).str.strip()
    if COMBO_COL in curr_df.columns:
        curr_df[COMBO_COL] = curr_df[COMBO_COL].astype(str).str.strip()

    curr_has_dupes = curr_df[key_col].duplicated().any() if key_col in curr_df.columns else False

    if single_file_mode:
        use_combo = curr_has_dupes and COMBO_COL in curr_df.columns
        join_keys = [key_col, COMBO_COL] if use_combo else [key_col]
        _has_closing_rate = 'Closing_Rate' in curr_df.columns

        required_curr = join_keys + [
            'Opening_Qty', 'Opening_Rate', 'Receiving_Qty', 'Receiving_Rate',
            'Rejection_Qty', 'Closing_Qty',
            'Opening_Value', 'Receiving_Value', 'Rejection_Value',
            'Closing_Value', 'Issued_Value'
        ]
        missing_curr = [c for c in required_curr if c not in curr_df.columns]
        if missing_curr:
            raise ValueError(f"File missing columns: {', '.join(missing_curr)}")

        df = curr_df.copy()
        df['Prev_Closing_Qty'] = df['Closing_Qty']
        df['Prev_Receiving_Value'] = df['Receiving_Value']
        df['Prev_Receiving_Qty'] = df['Receiving_Qty']
        df['Prev_Receiving_Rate'] = df['Receiving_Rate']
        if _has_closing_rate:
            df['Prev_Closing_Rate'] = df['Closing_Rate']
        else:
            df['Prev_Closing_Rate'] = df['Opening_Rate']

        is_new_part = pd.Series(False, index=df.index)
        validation_mode = 'Single File'

    else:
        if prev_df is None:
            raise ValueError("Previous month file is required for cross-month validation.")

        prev_df = prev_df.copy()
        if key_col in prev_df.columns:
            prev_df[key_col] = prev_df[key_col].astype(str).str.strip()
        if COMBO_COL in prev_df.columns:
            prev_df[COMBO_COL] = prev_df[COMBO_COL].astype(str).str.strip()

        prev_has_dupes = prev_df[key_col].duplicated().any() if key_col in prev_df.columns else False
        use_combo = (
            (curr_has_dupes or prev_has_dupes)
            and COMBO_COL in curr_df.columns
            and COMBO_COL in prev_df.columns
        )
        join_keys = [key_col, COMBO_COL] if use_combo else [key_col]

        required_curr = join_keys + [
            'Opening_Qty', 'Opening_Rate', 'Receiving_Qty', 'Receiving_Rate',
            'Rejection_Qty', 'Closing_Qty',
            'Opening_Value', 'Receiving_Value', 'Rejection_Value',
            'Closing_Value', 'Issued_Value'
        ]
        required_prev = join_keys + [
            'Closing_Qty', 'Receiving_Value', 'Receiving_Qty', 'Receiving_Rate'
        ]

        missing_curr = [c for c in required_curr if c not in curr_df.columns]
        missing_prev = [c for c in required_prev if c not in prev_df.columns]
        errors = []
        if missing_curr:
            errors.append(f"Current month file missing columns: {', '.join(missing_curr)}")
        if missing_prev:
            errors.append(f"Previous month file missing columns: {', '.join(missing_prev)}")
        if errors:
            raise ValueError("\n".join(errors))

        _has_closing_rate = 'Closing_Rate' in prev_df.columns

        prev_lookup_cols = join_keys + ['Closing_Qty', 'Receiving_Value', 'Receiving_Qty', 'Receiving_Rate']
        if _has_closing_rate:
            prev_lookup_cols.append('Closing_Rate')

        _agg = (
            prev_df[prev_lookup_cols]
            .groupby(join_keys, as_index=False, sort=False)
            .agg(
                Closing_Qty=('Closing_Qty', 'last'),
                Receiving_Value=('Receiving_Value', 'sum'),
                Receiving_Qty=('Receiving_Qty', 'sum'),
                Receiving_Rate=('Receiving_Rate', 'last'),
                **({'Closing_Rate': ('Closing_Rate', 'last')} if _has_closing_rate else {})
            )
        )
        rename_map = {
            'Closing_Qty': 'Prev_Closing_Qty',
            'Receiving_Value': 'Prev_Receiving_Value',
            'Receiving_Qty': 'Prev_Receiving_Qty',
            'Receiving_Rate': 'Prev_Receiving_Rate',
        }
        if _has_closing_rate:
            rename_map['Closing_Rate'] = 'Prev_Closing_Rate'
        prev_lookup = _agg.rename(columns=rename_map)

        prev_part_numbers = set(prev_df[key_col].dropna().unique())
        curr_df['__is_new_part__'] = ~curr_df[key_col].isin(prev_part_numbers)

        df = curr_df.merge(prev_lookup, on=join_keys, how='left')

        _prev_numeric_cols = [
            'Prev_Closing_Qty', 'Prev_Receiving_Value',
            'Prev_Receiving_Qty', 'Prev_Receiving_Rate'
        ]
        _composite_miss = df[_prev_numeric_cols].isna().all(axis=1)
        is_new_part = df['__is_new_part__'] | _composite_miss

        _prev_fill_cols = [
            'Prev_Closing_Qty', 'Prev_Receiving_Value',
            'Prev_Receiving_Qty', 'Prev_Receiving_Rate'
        ]
        if not _has_closing_rate:
            df['Prev_Closing_Rate'] = 0.0
        else:
            _prev_fill_cols.append('Prev_Closing_Rate')
        for col in _prev_fill_cols:
            df[col] = df[col].fillna(0)

        validation_mode = 'Cross Month'

    # Fill NaN in current columns with 0
    calc_cols = [
        'Opening_Qty', 'Opening_Rate', 'Receiving_Qty', 'Receiving_Rate',
        'Rejection_Qty', 'Closing_Qty',
        'Opening_Value', 'Receiving_Value', 'Rejection_Value',
        'Closing_Value', 'Issued_Value'
    ]
    for col in calc_cols:
        df[col] = df[col].fillna(0)

    # Qty uses a tight decimal tolerance (Logic 3 for quantities); Values use the user tolerance
    QTY_TOLERANCE = 0.01

    # ── Logic 1: PhysicalGap_Qty bridge ──────────────────────────────────────
    _phy_gap_col = _detect_phy_gap_col(df, phy_gap_col_override)
    phy_gap = df[_phy_gap_col].fillna(0).abs() if _phy_gap_col else pd.Series(0.0, index=df.index)

    # ── Opening Qty validation (Logics 1, 2, 3) ──────────────────────────────
    # Opening_Qty should equal Prev_Closing_Qty (from Dec)
    raw_gap = (df['Opening_Qty'] - df['Prev_Closing_Qty']).abs()

    v_open_qty = (
        is_new_part                                  # Logic 2: new part → auto Matched
        | (raw_gap <= QTY_TOLERANCE)                 # Logic 3: within decimal tolerance
        | ((raw_gap - phy_gap).abs() <= QTY_TOLERANCE)  # Logic 1: gap == PhysicalGap
    )

    # Opening Rate: informational only — not used in Final_Status
    v_open_rate = is_new_part | (
        (df['Opening_Rate'] - df['Prev_Closing_Rate']).abs() <= TOLERANCE
    )

    # ── Formula calculations ──────────────────────────────────────────────────
    # Formula 1: Opening_Value = Opening_Qty × Opening_Rate
    calc_Opening_Value   = df['Opening_Qty']   * df['Opening_Rate']

    # Formula 2: Receiving_Value = Receiving_Qty × Receiving_Rate
    calc_Receiving_Value = df['Receiving_Qty'] * df['Receiving_Rate']

    # Formula 3: Rejection_Value = Rejection_Qty × Receiving_Rate
    calc_Rejection_Value = df['Rejection_Qty'] * df['Receiving_Rate']

    # Formula 4: Closing_Value — two branches
    cond_a = df['Closing_Qty'] <= df['Receiving_Qty']

    calc_Closing_Value = np.where(
        cond_a,
        # Branch A (Closing_Qty ≤ Receiving_Qty):
        # Closing_Value = Receiving_Value + (Closing_Qty − Receiving_Qty) × Receiving_Rate
        calc_Receiving_Value + (df['Closing_Qty'] - df['Receiving_Qty']) * df['Receiving_Rate'],
        # Branch B (Closing_Qty > Receiving_Qty):
        # Closing_Value = Receiving_Value + Previous_Receiving_Value
        #               + (Closing_Qty − Receiving_Qty − Previous_Receiving_Qty) × Previous_Receiving_Rate
        calc_Receiving_Value
        + df['Prev_Receiving_Value']
        + (df['Closing_Qty'] - df['Receiving_Qty'] - df['Prev_Receiving_Qty'])
        * df['Prev_Receiving_Rate']
    )

    # Formula 5 (calc only, for diagnostics):
    # Issued_Value = Opening_Value + Receiving_Value − Closing_Value − Rejection_Value
    calc_Issued_Value = (
        calc_Opening_Value + calc_Receiving_Value
        - pd.Series(calc_Closing_Value, index=df.index)
        - calc_Rejection_Value
    )

    # ── Value-level validations ───────────────────────────────────────────────
    v1 = (calc_Opening_Value   - df['Opening_Value']).abs()   <= TOLERANCE
    v2 = (calc_Receiving_Value - df['Receiving_Value']).abs() <= TOLERANCE
    v3 = (calc_Rejection_Value - df['Rejection_Value']).abs() <= TOLERANCE
    # Branch B accumulates rounding from both current AND previous month values,
    # so allow up to 2× tolerance for Branch B rows (Branch A only needs 1× tolerance)
    _closing_diff_abs = (pd.Series(calc_Closing_Value, index=df.index) - df['Closing_Value']).abs()
    _v4_tol = pd.Series(np.where(cond_a, TOLERANCE, TOLERANCE * 2), index=df.index)
    v4 = _closing_diff_abs <= _v4_tol

    # Formula 5 — Issued_Value is a BALANCING FIGURE:
    # Excel stores it as a formula referencing the other four stored cells.
    # Comparing calc_Issued_Value (all-computed) against df['Issued_Value'] accumulates
    # rounding errors from v1–v4 and can fail even when all others pass.
    # Correct check: verify the stored values balance internally (near-exact).
    _issued_balance = (
        df['Opening_Value'] + df['Receiving_Value']
        - df['Closing_Value'] - df['Rejection_Value']
    )
    v5 = (_issued_balance - df['Issued_Value']).abs() <= TOLERANCE

    # ── Append status columns ─────────────────────────────────────────────────
    def ms(flag): return np.where(flag, "Matched", "Unmatched")

    df['Opening_Qty_Status']    = ms(v_open_qty)
    df['Opening_Rate_Status']   = ms(v_open_rate)   # informational only
    df['Opening_Value_Status']  = ms(v1)
    df['Receiving_Value_Status']= ms(v2)
    df['Rejection_Value_Status']= ms(v3)
    df['Closing_Value_Status']  = ms(v4)
    df['Issued_Value_Status']   = ms(v5)
    if single_file_mode:
        df['Is_New_Part'] = 'N/A'
    else:
        df['Is_New_Part'] = np.where(is_new_part, "Yes", "No")
    df['Validation_Mode'] = validation_mode

    # Diagnostic difference columns
    _calc_closing_s = pd.Series(calc_Closing_Value, index=df.index)
    df['Diff_Opening_Qty']    = (df['Opening_Qty'] - df['Prev_Closing_Qty']).round(4)
    df['PhyGap_Col_Used']     = _phy_gap_col if _phy_gap_col else "N/A"
    df['Diff_Opening_Value']  = (calc_Opening_Value   - df['Opening_Value']).round(4)
    df['Diff_Receiving_Value']= (calc_Receiving_Value - df['Receiving_Value']).round(4)
    df['Diff_Rejection_Value']= (calc_Rejection_Value - df['Rejection_Value']).round(4)
    df['Diff_Closing_Value']  = (_calc_closing_s      - df['Closing_Value']).round(4)
    df['Calc_Closing_Value']  = _calc_closing_s.round(4)
    df['Closing_Branch']      = np.where(cond_a, "A (Closing≤Receiving)", "B (Closing>Receiving)")
    df['Diff_Issued_Balance'] = (_issued_balance       - df['Issued_Value']).round(4)
    df['Diff_Issued_Calc']    = (calc_Issued_Value     - df['Issued_Value']).round(4)

    # Final status — value formulas only (Opening_Qty, Opening_Rate, Issued_Value are informational)
    all_ok = v1 & v2 & v3 & v4
    df['Final_Status'] = ms(all_ok)

    return df


def render_validation_results(result_df: pd.DataFrame, key_col: str, source_filename: str,
                              cross_month: bool = True):
    """Display stats, breakdown, preview, and download for validation output."""
    total = len(result_df)
    matched = (result_df['Final_Status'] == "Matched").sum()
    unmatched = total - matched
    match_rate = (matched / total * 100) if total > 0 else 0

    if cross_month:
        new_parts = (result_df['Is_New_Part'] == "Yes").sum()
        new_parts_html = f"""
                    <div class="stat-box">
                        <div class="stat-value" style="color:#facc15;">{new_parts}</div>
                        <div class="stat-label">New Parts</div>
                    </div>"""
    else:
        new_parts_html = ""

    st.markdown(f"""
    <div class="stats-container">
        <div class="stat-box">
            <div class="stat-value">{total}</div>
            <div class="stat-label">Total Rows</div>
        </div>
        <div class="stat-box">
            <div class="stat-value" style="color:#4ade80;">{matched}</div>
            <div class="stat-label">Matched</div>
        </div>
        <div class="stat-box">
            <div class="stat-value" style="color:#f87171;">{unmatched}</div>
            <div class="stat-label">Unmatched</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{match_rate:.1f}%</div>
            <div class="stat-label">Accuracy</div>
        </div>
        {new_parts_html}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("###  Formula-Level Status Breakdown")
    status_cols = [
        'Opening_Qty_Status', 'Opening_Rate_Status',
        'Opening_Value_Status', 'Receiving_Value_Status',
        'Rejection_Value_Status', 'Closing_Value_Status',
        'Issued_Value_Status', 'Final_Status'
    ]
    breakdown = {}
    for col in status_cols:
        unmatched_count = (result_df[col] == "Unmatched").sum()
        breakdown[col.replace("_Status", "")] = unmatched_count

    bd_df = pd.DataFrame.from_dict(breakdown, orient='index', columns=['Unmatched Count'])
    bd_df['Matched Count'] = total - bd_df['Unmatched Count']
    st.dataframe(bd_df, use_container_width=True)

    st.markdown("### Validation Preview (last 10 rows)")
    preview_cols = [key_col, 'Validation_Mode'] + status_cols + ['Is_New_Part']
    preview_cols = [c for c in preview_cols if c in result_df.columns]
    st.dataframe(result_df[preview_cols].tail(10), use_container_width=True)

    with st.expander(" View Full Result Table"):
        st.dataframe(result_df, use_container_width=True)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        result_df.to_excel(writer, index=False)

    st.markdown("---")
    st.download_button(
        label=" Download Validated Excel",
        data=output.getvalue(),
        file_name=f"Validated_{source_filename}",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


def _show_phy_gap_status(df: pd.DataFrame, phy_gap_override: str):
    override_clean = phy_gap_override.strip() if phy_gap_override else ""
    found_phy = (
        (override_clean and override_clean in df.columns)
        or any(c in df.columns for c in PHY_GAP_CANDIDATES)
    )
    if not found_phy:
        st.warning(
            "**Logic 1 (PhysicalGap) column NOT found** in the file. "
            "Opening_Qty mismatches will NOT be bridged by PhysicalGap logic. "
            "Enter the exact column name in the **PhysicalGap Column Name** field above."
        )
    else:
        detected = (
            override_clean if (override_clean and override_clean in df.columns)
            else next((c for c in PHY_GAP_CANDIDATES if c in df.columns), None)
        )
        st.success(f" PhysicalGap column found: **`{detected}`** — Logic 1 active")

def main():
    st.markdown('<div class="main-header">Inventory Valuator Pro</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated Cross-Month Material Valuation & Validation</div>', unsafe_allow_html=True)

    cfg1, cfg2, cfg3 = st.columns([3, 2, 1])
    with cfg1:
        key_col = st.text_input(
            " Join Key Column (must exist in uploaded file(s))",
            value="PartNumber",
            help="Column name that uniquely identifies each material row in the uploaded Excel file(s)"
        )
    with cfg2:
        phy_gap_override = st.text_input(
            "PhysicalGap Column Name (Logic 1)",
            value="",
            placeholder="e.g. PhyGap_Qty or leave blank to auto-detect",
            help="Exact column name from your file that contains the Physical Gap quantity. Leave blank to auto-detect."
        )
    with cfg3:
        tolerance = st.number_input(
            "Tolerance (₹)",
            min_value=0.0,
            value=1.0,
            step=0.5,
            format="%.2f",
            help="Max allowed difference between calculated and stored values."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("####  Previous Month Excel")
        prev_file = st.file_uploader("Upload previous month data", type=['xlsx', 'xls'], key="prev")
    with c2:
        st.markdown("####  Current Month Excel")
        curr_file = st.file_uploader("Upload current month data", type=['xlsx', 'xls'], key="curr")

    if prev_file and curr_file:
        try:
            with st.spinner('Reading Excel files...'):
                prev_df = pd.read_excel(prev_file)
                curr_df = pd.read_excel(curr_file)

            col1, col2 = st.columns(2)
            col1.success(f" Previous month: **{len(prev_df)}** rows loaded")
            col2.success(f" Current month: **{len(curr_df)}** rows loaded")

            st.info(" **Cross-month mode** — comparing current month against previous month data.")

            COMBO_COL = 'Combination'
            curr_has_dupes = curr_df[key_col].duplicated().any() if key_col in curr_df.columns else False
            prev_has_dupes = prev_df[key_col].duplicated().any() if key_col in prev_df.columns else False
            use_combo = (
                (curr_has_dupes or prev_has_dupes)
                and COMBO_COL in curr_df.columns
                and COMBO_COL in prev_df.columns
            )

            if use_combo:
                st.info(f" Duplicate `{key_col}` values detected → joining on **{key_col} + Combination** (composite key)")
            else:
                st.info(f" Joining on **{key_col}** (unique — no composite key needed)")

            _show_phy_gap_status(curr_df, phy_gap_override)

            if st.button(" Run Validation", key="run_cross"):
                with st.spinner('Processing cross-month formulas...'):
                    result_df = validate_inventory(
                        curr_df, key_col,
                        tolerance=tolerance,
                        phy_gap_col_override=phy_gap_override,
                        prev_df=prev_df,
                        single_file_mode=False,
                    )
                render_validation_results(result_df, key_col, curr_file.name, cross_month=True)

        except Exception as e:
            st.error(f" Error during processing: {str(e)}")
            st.warning("Please check that both files share the join key column and all required columns are present.")

    elif prev_file or curr_file:
        upload = curr_file if curr_file else prev_file
        slot_label = "Current Month" if curr_file else "Previous Month"
        try:
            with st.spinner('Reading Excel file...'):
                curr_df = pd.read_excel(upload)

            st.success(f" **{slot_label}** file loaded: **{len(curr_df)}** rows")
            st.info(
                " **Single-file mode** — previous-month values are taken from the same row "
                "in this file (Closing_Qty, Receiving_Value, etc.). No cross-file join."
            )

            _show_phy_gap_status(curr_df, phy_gap_override)

            if st.button(" Run Validation", key="run_single"):
                with st.spinner('Processing single-file formulas...'):
                    result_df = validate_inventory(
                        curr_df, key_col,
                        tolerance=tolerance,
                        phy_gap_col_override=phy_gap_override,
                        single_file_mode=True,
                    )
                render_validation_results(result_df, key_col, upload.name, cross_month=False)

        except Exception as e:
            st.error(f" Error during processing: {str(e)}")
            st.warning("Please check that the file has the join key column and all required columns.")

    else:
        st.markdown("""
        <div class="info-box">
         Upload <strong>one file</strong> for single-file validation, or <strong>both files</strong>
        for cross-month validation, then click <strong>Run Validation</strong>.
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
