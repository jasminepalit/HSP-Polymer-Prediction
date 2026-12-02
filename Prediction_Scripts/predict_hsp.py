#!/usr/bin/env python3
"""
Predict Hansen Solubility Parameters (HSP) with the trained group-residual models.

Workflow
--------
SMILES
  -> groupContrib.predict_hsp_first_order()
  -> first-order group HSP values
  -> Mordred descriptors
  -> exact descriptors saved with each residual pipeline
  -> predicted residuals
  -> corrected HSP = group HSP + residual

Expected files in the same directory as this script (unless paths are supplied):
    dD_MPa12__dirty__pearson__GradientBoostingRegressor.joblib
    DP_MPa12__dirty__pearson__HistGradientBoostingRegressor.joblib
    dH_MPa12__dirty__pearson__ExtraTreesRegressor.joblib

The external group-contribution module is expected to be importable as:
    import groupContrib as gc

and to provide:
    gc.predict_hsp_first_order(smiles)

The saved model files contain:
    {
        "pipeline": sklearn Pipeline,
        "features": exact Mordred feature names,
        ...
    }

No model training is performed here.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
import pandas as pd

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from mordred import Calculator, descriptors


# Your existing first-order group contribution implementation.
# groupContrib.py provides predict_hsp_first_order().
import Prediction_Scripts.groupContrib as gc


SCRIPT_DIR = Path(__file__).resolve().parent

MODEL_FILES = {
    "dD": "dD_MPa12__dirty__pearson__GradientBoostingRegressor.joblib",
    "DP": "DP_MPa12__dirty__pearson__HistGradientBoostingRegressor.joblib",
    "dH": "dH_MPa12__dirty__pearson__ExtraTreesRegressor.joblib",
}

GROUP_COLUMNS = {
    "dD": "delta_d",
    "DP": "delta_p",
    "dH": "delta_hb",
}

def load_models():
    # The models folder is located next to this script
    model_dir = Path(__file__).resolve().parent / "models"

    model_files = {
        "dD": "dD_MPa12__dirty__pearson__GradientBoostingRegressor.joblib",
        "DP": "DP_MPa12__dirty__pearson__HistGradientBoostingRegressor.joblib",
        "dH": "dH_MPa12__dirty__pearson__ExtraTreesRegressor.joblib",
    }

    models = {}

    for key, filename in model_files.items():
        model_path = model_dir / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found:\n{model_path}"
            )

        models[key] = joblib.load(model_path)

        if not isinstance(models[key], dict):
            raise TypeError(
                f"Unexpected model format in {model_path}"
            )

        if "pipeline" not in models[key] or "features" not in models[key]:
            raise KeyError(
                f"Model {model_path} must contain 'pipeline' and 'features'"
            )

    return models


def calculate_mordred(smiles: str) -> pd.DataFrame:
    """
    Calculate the full 2D Mordred descriptor set for one valid SMILES.

    This matches the training workflow's:
        Calculator(descriptors, ignore_3D=True)
    """
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    calc = Calculator(descriptors, ignore_3D=True)

    # Mordred returns descriptor objects as column names; convert them to
    # strings so they match the feature names saved with the pipelines.
    mordred_df = calc.pandas([mol], nproc=1)
    mordred_df.columns = [str(c) for c in mordred_df.columns]

    return mordred_df

def get_group_hsp(smiles):
    """
    Calculate first-order group-contribution HSP for one SMILES.
    """

    result = gc.predict_hsp_first_order([smiles])

    if result.empty:
        raise ValueError(f"No group-contribution result for {smiles}")

    row = result.iloc[0]

    return {
        "delta_d": row["delta_d"],
        "delta_p": row["delta_p"],
        "delta_hb": row["delta_hb"],
    }


def predict_one(
    smiles: str,
    models: dict,
) -> dict[str, float | str]:
    """Predict group HSP, residuals, and corrected HSP for one SMILES."""
    # Validate once up front.
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    group_hsp = get_group_hsp(smiles)

    # Exact Mordred descriptor calculation used by the original workflow.
    mordred_df = calculate_mordred(smiles)

    output: dict[str, float | str] = {"SMILES": smiles}

    for hsp in ("dD", "DP", "dH"):
        model_info = models[hsp]
        features = list(model_info["features"])

        missing = [f for f in features if f not in mordred_df.columns]
        if missing:
            raise KeyError(
                f"{hsp} model requires {len(missing)} Mordred descriptor(s) "
                f"that were not generated. First missing: {missing[:10]}"
            )

        # Preserve the exact saved feature order.
        X = (
            mordred_df.loc[:, features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        if X.isna().any().any():
            bad = X.columns[X.isna().any()].tolist()
            raise ValueError(
                f"{hsp} Mordred input contains NaN/invalid values in: {bad}"
            )

        pipeline = model_info["pipeline"]
        residual = float(np.asarray(pipeline.predict(X)).reshape(-1)[0])
        corrected = group_hsp[hsp] + residual

        output[f"{hsp}_group"] = group_hsp[hsp]
        output[f"{hsp}_residual"] = residual
        output[f"{hsp}_corrected"] = corrected

    return output


def predict_csv(
    input_csv: Path,
    output_csv: Path,
    models: dict,
    smiles_column: str,
) -> None:
    """Predict a CSV of SMILES and save the results."""
    df = pd.read_csv(input_csv)

    if smiles_column not in df.columns:
        raise KeyError(
            f"SMILES column {smiles_column!r} was not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    records = []

    for i, value in enumerate(df[smiles_column]):
        smiles = str(value).strip()

        try:
            prediction = predict_one(smiles, models)
            prediction["status"] = "ok"
            prediction["error"] = ""
        except Exception as exc:
            prediction = {
                "SMILES": smiles,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }

        records.append(prediction)

        print(f"[{i + 1}/{len(df)}] {smiles}: {prediction['status']}")

    predictions = pd.DataFrame(records)

    # Preserve the original input columns and append prediction columns.
    result = pd.concat(
        [df.reset_index(drop=True), predictions.drop(columns=["SMILES"])],
        axis=1,
    )

    result.to_csv(output_csv, index=False)
    print(f"\nSaved predictions to: {output_csv}")

def predict_smiles(smiles_list):
    """
    Predict HSP values for a list of SMILES strings.

    Parameters
    ----------
    smiles_list : list[str]
        List of SMILES strings.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing SMILES, group-contribution HSPs,
        predicted residuals, and corrected HSPs.
    """

    models = load_models()

    results = []

    for smiles in smiles_list:
        try:
            # Group contribution prediction
            group_hsp = get_group_hsp(smiles)

            # Mordred descriptors
            mordred_df = calculate_mordred(smiles)

            row = {
                "SMILES": smiles,

                "Group_dD": group_hsp["delta_d"],
                "Group_dP": group_hsp["delta_p"],
                "Group_dH": group_hsp["delta_hb"],
            }

            # Predict residuals and corrected HSPs
            for key, group_key in [
                ("dD", "delta_d"),
                ("DP", "delta_p"),
                ("dH", "delta_hb"),
            ]:
                model_info = models[key]

                pipeline = model_info["pipeline"]
                features = model_info["features"]

                X = mordred_df[features]

                residual = pipeline.predict(X)[0]

                corrected = group_hsp[group_key] + residual

                row[f"Residual_{key}"] = residual
                row[f"Predicted_{key}"] = corrected

            results.append(row)

        except Exception as e:
            print(f"Error predicting {smiles}: {e}")

            results.append({
                "SMILES": smiles,
                "Group_dD": None,
                "Group_dP": None,
                "Group_dH": None,
                "Residual_dD": None,
                "Residual_DP": None,
                "Residual_dH": None,
                "Predicted_dD": None,
                "Predicted_DP": None,
                "Predicted_dH": None,
            })

    return pd.DataFrame(results)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict HSP values using group contributions + trained residual models."
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--smiles",
        help="Single SMILES string to predict.",
    )
    input_group.add_argument(
        "--csv",
        type=Path,
        help="CSV containing a SMILES column.",
    )

    parser.add_argument(
        "--smiles-column",
        default="SMILES",
        help="SMILES column name when using --csv (default: SMILES).",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("hsp_predictions.csv"),
        help="Output CSV path when using --csv.",
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Directory containing the three .joblib model files.",
    )

    args = parser.parse_args()

    # The saved pipelines were trained with scikit-learn 1.6.1.
    # sklearn emits an InconsistentVersionWarning if a newer sklearn loads them.
    warnings.filterwarnings(
        "default",
        message="Trying to unpickle estimator.*",
        category=UserWarning,
    )

    models = load_models(args.model_dir)

    if args.smiles is not None:
        result = predict_one(args.smiles.strip(), models)

        print("\nHSP prediction")
        print("=" * 50)
        print(f"SMILES: {result['SMILES']}")
        print()
        print(f"δD  group:     {result['dD_group']:.6f}")
        print(f"δD  residual:  {result['dD_residual']:+.6f}")
        print(f"δD  corrected: {result['dD_corrected']:.6f}")
        print()
        print(f"δP  group:     {result['DP_group']:.6f}")
        print(f"δP  residual:  {result['DP_residual']:+.6f}")
        print(f"δP  corrected: {result['DP_corrected']:.6f}")
        print()
        print(f"δH  group:     {result['dH_group']:.6f}")
        print(f"δH  residual:  {result['dH_residual']:+.6f}")
        print(f"δH  corrected: {result['dH_corrected']:.6f}")

    else:
        predict_csv(
            input_csv=args.csv,
            output_csv=args.output,
            models=models,
            smiles_column=args.smiles_column,
        )


if __name__ == "__main__":
    main()
