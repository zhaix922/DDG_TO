"""
python admet/merge_predict.py \
  -p outputs/2025-08-29/16-28-57/rf_predictions_bbbp_thr0.5.csv \
  -a admet/admet_predictions_bbbp.csv \
  -o admet/final_predict_bbbp.csv

python admet/merge_predict.py \
  -p outputs/2025-09-22/16-12-10/rf_predictions_bace_thr0.7.csv \
  -a admet/admet_predictions_bace.csv \
  -o admet/final_predict_bace.csv

"""

import argparse
import sys
import pandas as pd

def find_smiles_col(columns):
    
    for c in columns:
        if str(c).strip().lower() == "smiles":
            return c
    return None

def normalize_smiles_series(s):
    
    return s.astype(str).str.strip()

def main():
    ap = argparse.ArgumentParser(description="Merge two prediction CSVs by SMILES.")
    ap.add_argument("-p", "--primary", required=True, help="Primary CSV (e.g., rf_predictions_bbbp_thr0.5.csv)")
    ap.add_argument("-a", "--admet",   required=True, help="ADMET CSV (e.g., admet_predictions_bbbp.csv)")
    ap.add_argument("-o", "--output",  required=True, help="Output CSV (e.g., final_predict_bbbp.csv)")
    args = ap.parse_args()

    try:
        df_p = pd.read_csv(args.primary)
    except Exception as e:
        print(f"[Error] Failture: {args.primary}\n{e}", file=sys.stderr)
        sys.exit(1)
    try:
        df_a = pd.read_csv(args.admet)
    except Exception as e:
        print(f"[Error] Failture: {args.admet}\n{e}", file=sys.stderr)
        sys.exit(1)

    p_smiles = find_smiles_col(df_p.columns)
    a_smiles = find_smiles_col(df_a.columns)
    if p_smiles is None or a_smiles is None:
        print("[Error] Fail to find 'smiles'.", file=sys.stderr)
        print("Primary file columns:", list(df_p.columns), file=sys.stderr)
        print("ADMET file columns:", list(df_a.columns), file=sys.stderr)
        sys.exit(1)
    
    df_p = df_p.rename(columns={p_smiles: "smiles"}).copy()
    df_a = df_a.rename(columns={a_smiles: "smiles"}).copy()
    df_p["smiles"] = normalize_smiles_series(df_p["smiles"])
    df_a["smiles"] = normalize_smiles_series(df_a["smiles"])

    p_before = len(df_p)
    a_before = len(df_a)
    df_p = df_p.drop_duplicates(subset=["smiles"], keep="first")
    df_a = df_a.drop_duplicates(subset=["smiles"], keep="first")
    p_dups = p_before - len(df_p)
    a_dups = a_before - len(df_a)
    
    admet_extra_cols = [c for c in df_a.columns if c not in df_p.columns]
    merge_cols_order = list(df_p.columns) + admet_extra_cols

    merged = pd.merge(df_p, df_a, on="smiles", how="inner")

    unmatched_p = set(df_p["smiles"]) - set(merged["smiles"])
    unmatched_a = set(df_a["smiles"]) - set(merged["smiles"])

    merged = merged.reindex(columns=merge_cols_order)

    try:
        merged.to_csv(args.output, index=False)
    except Exception as e:
        print(f"[Error] Fail to write output: {args.output}\n{e}", file=sys.stderr)
        sys.exit(1)

    # Minimal report
    print(f"[OK] Merge completed: {args.output}")
    print(f"    Primary file rows: {p_before} (deduplicated {len(df_p)}, duplicates {p_dups})")
    print(f"    ADMET file rows: {a_before} (deduplicated {len(df_a)}, duplicates {a_dups})")
    print(f"    Merged rows: {len(merged)}")
    if unmatched_p:
        print(f"    Primary file samples not matched in ADMET: {len(unmatched_p)}")
    if unmatched_a:
        print(f"    ADMET samples not matched in Primary file: {len(unmatched_a)}")

if __name__ == "__main__":
    main()
