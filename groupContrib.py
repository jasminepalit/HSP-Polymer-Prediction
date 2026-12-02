from __future__ import annotations

from io import StringIO
from typing import Callable, Mapping, Sequence, Union

import numpy as np
import pandas as pd


# =============================================================================
# DIGITIZED CONTRIBUTION TABLES
# =============================================================================

FIRST_ORDER_TABLE_RAW = """label|key|delta_d|delta_p|delta_hb
-CH3|CH3|-0.9714|-1.6448|-0.7813
-CH2|CH2|-0.0269|-0.3045|-0.4119
-CH<|CH|0.6450|0.6491|-0.2018
>C<|C|1.2686|2.0838|0.0866
CH2=CH-|CH2=CH|-1.0585|-2.0035|-1.2985
-CH=CH-|CH=CH|0.0048|-0.2984|-0.0400
CH2=C<|CH2=C|-0.4829|-0.7794|-0.8260
-CH=C<|CH=C|0.5372|-0.9024|-1.8872
>C=C<|C=C|0.3592|1.0526|-15.4659
CH2=C=CH-|CH2=C=CH|-1.6518|***|-0.9980
CH#C-|CH#C|0.2320|-1.3294|1.0736
C#C|C#C|-0.2028|-0.7598|-1.1083
ACH|ACH|0.1105|-0.5303|-0.4305
AC|AC|0.8446|0.6187|0.0084
ACCH3|ACCH3|0.2174|-0.5705|-1.1473
ACCH2-|ACCH2|-0.6933|0.6517|-0.1375
CH3CO|CH3CO|-0.3551|2.3192|-1.3078
CH2CO|CH2CO|0.6527|3.7328|-0.5344
CHO (aldehydes)|CHO|-0.4030|3.4734|0.1687
COOH|COOH|-0.2910|0.9042|3.7391
CH3COO|CH3COO|-0.5401|-0.3970|1.5826
CH2COO|CH2COO|0.2913|3.6462|1.2523
HCOO|HCOO|***|1.9308|2.1202
COO|COO|0.2039|3.4637|1.1389
OH|OH|-0.3462|1.1404|7.1908
ACOH|ACOH|0.5288|1.1010|6.9580
CH3O|CH3O|-0.5828|0.1764|0.1460
CH2O|CH2O|0.0310|0.8826|-0.1528
CHO (ethers)|CH-O|0.8833|1.6853|0.4470
C2H5O2|C2H5O2|-0.1249|3.6422|8.3579
CH2O (cyclic)|CH2O-cyc|0.2753|0.1994|-0.1610
CH2NH2|CH2NH2|-0.5828|1.4084|2.5920
CHNH2|CHNH2|0.0112|-1.1989|0.3818
CH3NH|CH3NH|***|0.6777|5.6646
CH2NH|CH2NH|0.8116|0.9412|1.3400
CH3N|CH3N|0.8769|1.2046|1.6062
CH2N|CH2N|1.4681|2.8345|1.2505
ACNH2|ACNH2|1.6987|1.6761|4.5274
CONH2|CONH2|-0.0689|6.0694|5.2280
CON(CH3)2|CON(CH3)2|0.4482|5.7899|3.0020
CH2SH|CH2SH|1.2797|-0.8223|4.4646
CH3S|CH3S|***|0.4944|-1.4861
CH2S|CH2S|1.0595|0.7530|-0.2287
I|I|0.7797|0.6777|0.2646
Br|Br|0.5717|0.6997|-1.0722
CH2Cl|CH2Cl|0.2623|0.5970|-0.5364
CHCl|CHCl|0.4462|2.8060|-1.4125
CCl|CCl|2.7576|2.0406|0.1101
CHCl2|CHCl2|1.1797|1.8361|-3.2861
CCl2|CCl2|0.3653|0.1696|-1.4334
CCl3|CCl3|***|1.2777|-2.6354
ACCl|ACCl|0.8475|-0.0339|-0.7840
ACF|ACF|0.1170|0.1856|-0.7182
Cl-(C=C)|C=C-Cl|0.2289|2.3444|3.8893
CF3|CF3|-0.2293|-1.9735|-1.4665
CH2NO2|CH2NO2|***|6.8944|-1.2861
CHNO2|CHNO2|***|8.0347|-2.3167
ACNO2|ACNO2|1.4195|4.4838|-0.7167
CH2CN|CH2CN|-0.3392|6.5341|-0.8892
CF2|CF2|-0.9729|***|***
CF|CF|0.1707|***|***
F (except as above)|F|-0.7069|***|***
CH2=C=C<|CH2=C=C|-0.2804|***|-1.9167
O (except as above)|O|0.0472|3.3432|0.0256
Cl (except as above)|Cl|0.2256|1.8711|-0.3295
>C=N-|C=N|-0.3074|-0.0012|-5.3956
-CH=N-|CH=N|0.9672|1.9728|0.7668
NH (except as above)|NH|***|0.0103|2.2086
CN (except as above)|CN|0.0861|6.5331|-0.6849
O=C=N-|O=C=N|-0.1306|1.6102|4.0461
SH (except as above)|SH|1.0427|1.9813|4.8181
S (except as above)|S|1.4899|9.2072|-0.6250
SO2|SO2|1.5502|11.1758|0.1055
>C=S|C=S|0.7747|0.0683|3.4080
>C=O (except as above)|C=O|-0.4343|0.7905|1.8147
N (except as above)|N|1.5438|2.5780|1.1189
"""

SECOND_ORDER_TABLE_RAW = """label|key|delta_d|delta_p|delta_hb
(CH3)2-CH-|(CH3)2CH|0.0460|0.0019|0.3149
(CH3)3-C-|(CH3)3C|-0.0738|1.1881|-0.2966
ring of 5 carbons|C5-ring|-0.6681|-2.3430|-0.3079
ring of 6 carbons|C6-ring|-0.3874|-3.6432|***
-C=C-C=C-|C=C-C=C|-0.1355|-3.5085|-1.0795
CH3-C=|CH3-C=|-0.0785|0.3316|0.3875
-CH2-C=|CH2-C=|-0.3236|-2.3179|-0.5836
>C{H or C}-C=|CH-C= / C-C=|-0.2798|***|-1.1164
string in cyclic|Ccyc-C|-0.1945|***|***
CH3(CO)CH2-|CH3-CO-CH2|-0.0451|-0.3383|-0.4083
Ccyclic=O|Ccyc=O|-0.2981|0.4497|-0.4794
ACCOOH|AC-COOH|-0.2293|-0.6349|-0.9030
>C{H or C}-COOH|CH-COOH / C-COOH|***|-0.2187|1.1460
CH3(CO)OC{H or C}<|CH3COO-CH|-0.5220|-0.0652|0.3085
(CO)C{H2}COO|CO-CH2-COO|***|-2.3792|0.8412
(CO)O(CO)|CO-O-CO|-0.2707|-1.0562|1.6335
ACHO|AC-CHO|0.3772|-1.8110|-1.0096
>CHOH|CH-OH|0.1123|0.2564|-0.1928
>CN{H or C}(in cyclic)|Ccyc-NH-Ccyc|0.2218|-2.2018|-0.0452
-S-(in cyclic)|S-cyc|0.4892|0.3040|0.2297
ACBr|AC-Br|0.1234|-0.4495|0.3397
(C=C)-Br|C=C-Br|-0.4059|-0.0024|-1.1304
ring of 3 carbons|C3-ring|0.0200|1.8288|-0.8073
ACCOO|AC-COO|-0.1847|0.4059|-0.1921
AC(ACHm)2AC(ACHn)2|AC-AC_fused|-0.3751|-1.2980|0.6844
Ocyclic-Ccyclic=O|Ocyc-Ccyc=O|0.2468|2.7501|0.1220
AC-O-AC|AC-O-AC|-0.5646|-3.4329|2.0830
CcyclicHm=Ncyclic-CcyclicHn=CcyclicHp|Ccyc=N-Ccyc|0.7002|0.0691|-2.7661
NcyclicHm-Ccyclic=O|Ncyc-Ccyc=O|0.2956|2.8958|1.3125
-O-CHm-O-CHn-|O-CH2-O|0.0839|0.3451|0.3767
C(=O)-C-C(=O)|CO-CH2-CO|-0.4862|-0.4888|1.2482
"""

HSP_CONSTANTS = {
    "delta_d": 17.3231,
    "delta_p": 7.3548,
    "delta_hb": 7.9793,
}


# =============================================================================
# TABLE LOADING
# =============================================================================

def _load_contribution_table(raw_text: str) -> pd.DataFrame:
    df = pd.read_csv(StringIO(raw_text), sep="|", dtype=str)
    for col in ["delta_d", "delta_p", "delta_hb"]:
        df[col] = pd.to_numeric(df[col].replace("***", np.nan), errors="coerce")
    return df.set_index("key").sort_index()


FIRST_ORDER_DF = _load_contribution_table(FIRST_ORDER_TABLE_RAW)
SECOND_ORDER_DF = _load_contribution_table(SECOND_ORDER_TABLE_RAW)


# =============================================================================
# UGROPY GROUP NORMALIZATION
# =============================================================================

def normalize_ugropy_group_keys(
    group_counts: Mapping[str, int],
    backend: str = "agani_primary",
) -> dict[str, int]:
    """
    Normalize ugropy subgroup labels into the canonical first-order
    contribution-table keys used by this script.

    Parameters
    ----------
    group_counts : Mapping[str, int]
        Raw subgroup counts from ugropy.
    backend : str
        ugropy backend name.

    Returns
    -------
    dict[str, int]
        Canonicalized group counts.
    """
    if not group_counts:
        return {}

    # These typically match the contribution-table keys best.
    if backend in {"unifac", "psrk", "agani_primary"}:
        return {str(k).strip(): int(v) for k, v in group_counts.items() if v}

    # Optional fallback normalization for other ugropy methods.
    alias_map = {
        # Dortmund-style
        "OH (P)": "OH",

        # Joback-style
        "-CH3": "CH3",
        "-CH2-": "CH2",
        ">CH-": "CH",
        ">C<": "C",
        "-OH (alcohol)": "OH",
        "-OH (phenol)": "ACOH",
    }

    normalized: dict[str, int] = {}
    for raw_key, count in group_counts.items():
        if not count:
            continue
        key = alias_map.get(str(raw_key).strip(), str(raw_key).strip())
        normalized[key] = normalized.get(key, 0) + int(count)

    return normalized


def ugropy_first_order_counts(
    smiles: str,
    backend: str = "agani_primary",
) -> dict[str, int]:
    """
    Extract first-order group counts from a SMILES string using ugropy.

    Parameters
    ----------
    smiles : str
        Molecule SMILES string.
    backend : str, default="unifac"
        ugropy method to use. Supported:
        - "unifac"
        - "psrk"
        - "agani_primary"
        - "dortmund"
        - "joback"

    Returns
    -------
    dict[str, int]
        Group counts using canonical first-order keys.
    """
    from ugropy import Groups

    groups = Groups(smiles, "smiles")

    if backend == "unifac":
        raw = groups.unifac.subgroups
    elif backend == "psrk":
        raw = groups.psrk.subgroups
    elif backend == "agani_primary":
        raw = groups.agani.primary.subgroups
    elif backend == "dortmund":
        raw = groups.dortmund.subgroups
    elif backend == "joback":
        raw = groups.joback.subgroups
    else:
        raise ValueError(
            f"Unsupported backend '{backend}'. "
            "Use one of: 'unifac', 'psrk', 'agani_primary', 'dortmund', 'joback'."
        )

    return normalize_ugropy_group_keys(raw, backend=backend)


# =============================================================================
# CORE FIRST-ORDER HSP CALCULATION
# =============================================================================

def hsp_from_first_order_counts(
    counts_df: pd.DataFrame,
    contribution_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute first-order-only Hansen solubility parameters from a count matrix.

    Parameters
    ----------
    counts_df : pd.DataFrame
        Rows = molecules
        Columns = first-order group keys
        Values = group counts
    contribution_df : pd.DataFrame, optional
        Defaults to FIRST_ORDER_DF.

    Returns
    -------
    pd.DataFrame
        Columns:
        - delta_d
        - delta_p
        - delta_hb
        - warnings
    """
    if contribution_df is None:
        contribution_df = FIRST_ORDER_DF

    counts_df = counts_df.copy().fillna(0.0)
    counts_df = counts_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    result = pd.DataFrame(index=counts_df.index)
    warnings_per_row = [[] for _ in range(len(counts_df))]

    known_keys = set(contribution_df.index)
    input_keys = set(counts_df.columns)
    unknown_keys = sorted(input_keys - known_keys)

    if unknown_keys:
        unknown_mask = counts_df[unknown_keys].sum(axis=1) > 0
        for row_idx in counts_df.index[unknown_mask]:
            present = [g for g in unknown_keys if counts_df.loc[row_idx, g] != 0]
            warnings_per_row[counts_df.index.get_loc(row_idx)].append(
                f"Unknown first-order group keys not found in contribution table: {present}. Skipped."
            )

    all_keys = list(counts_df.columns)

    for param in ["delta_d", "delta_p", "delta_hb"]:
        contrib = contribution_df[param].reindex(all_keys)

        missing_keys = contrib[contrib.isna()].index.tolist()
        if missing_keys:
            missing_mask = counts_df[missing_keys].sum(axis=1) > 0
            for row_idx in counts_df.index[missing_mask]:
                present = [g for g in missing_keys if counts_df.loc[row_idx, g] != 0]
                warnings_per_row[counts_df.index.get_loc(row_idx)].append(
                    f"Missing {param} contribution values for groups: {present}. Skipped."
                )

        safe_contrib = contrib.fillna(0.0)

        result[param] = (
            counts_df.reindex(columns=all_keys, fill_value=0.0).to_numpy()
            @ safe_contrib.to_numpy()
        )
        result[param] = result[param] + HSP_CONSTANTS[param]

    result["warnings"] = warnings_per_row
    return result


# =============================================================================
# PUBLIC BATCH PREDICTION FUNCTION
# =============================================================================

def predict_hsp_first_order(
    smiles: Union[str, Sequence[str]],
    count_extractor: Callable[[str], Mapping[str, int]] | None = None,
    ugropy_backend: str = "agani_primary",
    include_counts: bool = True,
    include_second_order_table: bool = False,
) -> pd.DataFrame:
    """
    Batch-ready first-order-only HSP prediction.

    Parameters
    ----------
    smiles : str or sequence[str]
        Single SMILES string or list-like of SMILES strings.
    count_extractor : callable, optional
        Function that takes one SMILES and returns {group_key: count}.
        If None, ugropy_first_order_counts() is used.
    ugropy_backend : str, default="unifac"
        ugropy backend if count_extractor is None.
    include_counts : bool, default=True
        Include parsed first-order counts in the output.
    include_second_order_table : bool, default=False
        If True, include second-order table keys as metadata only.
        These are NOT used in the current calculation.

    Returns
    -------
    pd.DataFrame
        Columns:
        - smiles
        - delta_d
        - delta_p
        - delta_hb
        - warnings
        - first_order_counts (optional)
        - second_order_table_keys (optional metadata only)
    """
    if isinstance(smiles, str):
        smiles_list = [smiles]
    else:
        smiles_list = list(smiles)

    if count_extractor is None:
        def count_extractor(smi: str):
            return ugropy_first_order_counts(smi, backend=ugropy_backend)

    count_records = []
    parse_warnings = [[] for _ in smiles_list]

    for i, smi in enumerate(smiles_list):
        try:
            counts = dict(count_extractor(smi))
        except Exception as exc:
            counts = {}
            parse_warnings[i].append(
                f"Count extraction failed: {type(exc).__name__}: {exc}"
            )
        count_records.append(counts)

    counts_df = pd.DataFrame.from_records(count_records).fillna(0.0)
    counts_df.index = range(len(smiles_list))

    hsp_df = hsp_from_first_order_counts(counts_df)

    merged_warnings = []
    for i in range(len(smiles_list)):
        merged_warnings.append(parse_warnings[i] + hsp_df.loc[i, "warnings"])

    out = pd.DataFrame({
        "smiles": smiles_list,
        "delta_d": hsp_df["delta_d"].values,
        "delta_p": hsp_df["delta_p"].values,
        "delta_hb": hsp_df["delta_hb"].values,
        "warnings": merged_warnings,
    })

    if include_counts:
        out["first_order_counts"] = count_records

    if include_second_order_table:
        out["second_order_table_keys"] = [SECOND_ORDER_DF.index.tolist()] * len(out)

    return out


# =============================================================================
# OPTIONAL HELPERS
# =============================================================================

def make_manual_count_extractor(mapping: Mapping[str, Mapping[str, int]]):
    """
    Helper for testing the pipeline without ugropy.
    """
    def _extractor(smiles: str) -> Mapping[str, int]:
        if smiles not in mapping:
            raise KeyError(f"No manual group counts defined for SMILES: {smiles}")
        return mapping[smiles]
    return _extractor


def get_first_order_table() -> pd.DataFrame:
    """Return a copy of the digitized first-order table."""
    return FIRST_ORDER_DF.copy()


def get_second_order_table() -> pd.DataFrame:
    """
    Return a copy of the digitized second-order table.

    Notes
    -----
    This table is currently stored for future use only.
    It is NOT used in:
    - group extraction
    - equation evaluation
    - second-order matching
    """
    return SECOND_ORDER_DF.copy()


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Example 1: single SMILES
    try:
        df_single = predict_hsp_first_order("CN1CCCC(=O)1")
        print("Single-SMILES prediction:")
        print(df_single['warnings'])
        print(df_single['delta_d'])
        print(df_single['delta_p'])
        print(df_single['delta_hb'])

        print()
    except Exception as exc:
        print("Single example failed:", exc)
        print()

    # Example 2: batch SMILES
    try:
        df_batch = predict_hsp_first_order([
            "CCCO",          # 1-propanol
            "Cc1ccccc1",     # toluene
            "CN1CCCC(=O)1",  # N-methyl-2-pyrrolidone
        ])
        print("Batch prediction:")
        print(df_batch)
        print()
    except Exception as exc:
        print("Batch example failed:", exc)
        print()

    # Example 3: inspect contribution tables
    # print("First-order table preview:")
    # print(get_first_order_table().head())
    # print()
    #
    # print("Second-order table preview (stored, not yet used):")
    # print(get_second_order_table().head())