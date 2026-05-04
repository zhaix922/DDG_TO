"""
    python admet/extract_admet.py -i full_admet_predictions_bbbp.csv -o admet_predictions_bbbp.csv

    python admet/extract_admet.py -i full_admet_predictions_bace.csv -o admet_predictions_bace.csv
"""

import argparse
import sys
import pandas as pd

ALIASES = {
    "smiles": ["smiles"],
    "herg": ["herg", "herg_pred", "herg_inhibitor", "herg_probability", "herg_prob"],
    "ames": ["ames", "ames_pred", "ames_probability", "ames_prob"],
    "pgp": ["pgp", "p-gp", "p_gp", "pgp_broccatelli", "pgp_probability", "pgp_prob"],
}


CYP_ALIASES = {
    "cyp1a2": ["cyp1a2", "cyp1a2_veith", "cyp1a2_pred", "cyp1a2_prob"],
    "cyp2c19": ["cyp2c19", "cyp2c19_veith", "cyp2c19_pred", "cyp2c19_prob"],
    "cyp2c9": ["cyp2c9", "cyp2c9_veith", "cyp2c9_pred", "cyp2c9_prob"],
    "cyp2d6": ["cyp2d6", "cyp2d6_veith", "cyp2d6_pred", "cyp2d6_prob"],
    "cyp3a4": ["cyp3a4", "cyp3a4_veith", "cyp3a4_pred", "cyp3a4_prob"],
}

def find_column(df_columns, candidates):
    
    cols_lower = {c.lower(): c for c in df_columns}
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    return None

def resolve_columns(df):
    
    mapping = {}
    for key, cand_list in ALIASES.items():
        col = find_column(df.columns, [c.lower() for c in cand_list])
        mapping[key] = col

    cyp_cols_found = []
    for _, cand_list in CYP_ALIASES.items():
        col = find_column(df.columns, [c.lower() for c in cand_list])
        if col is not None:
            cyp_cols_found.append(col)

    return mapping, cyp_cols_found

def main():
    parser = argparse.ArgumentParser(description=" ADMET and compute CYP_inhibition_mean。")
    parser.add_argument("-i", "--input", required=True, help="Input CSV path")
    parser.add_argument("-o", "--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        print(f"[Error] Failed to read input CSV: {e}", file=sys.stderr)
        sys.exit(1)

    mapping, cyp_cols = resolve_columns(df)

    
    essentials = ["smiles", "herg", "ames", "pgp"]
    missing_essentials = [k for k in essentials if mapping.get(k) is None]
    if missing_essentials:
        print("[Warning] Missing essential columns:", ", ".join(missing_essentials), file=sys.stderr)
        print("         Detected columns:", ", ".join(df.columns), file=sys.stderr)

    if not cyp_cols:
        print("[Warning] No CYP columns detected. CYP_inhibition_mean will be NaN.", file=sys.stderr)
    else:
        
        df[cyp_cols] = df[cyp_cols].apply(pd.to_numeric, errors="coerce")
        df["CYP_inhibition_mean"] = df[cyp_cols].mean(axis=1, skipna=True)

    
    out_cols = []
    if mapping.get("smiles"): out_cols.append(mapping["smiles"])
    if mapping.get("herg"): out_cols.append(mapping["herg"])
    if mapping.get("ames"): out_cols.append(mapping["ames"])
    if mapping.get("pgp"): out_cols.append(mapping["pgp"])
    if "CYP_inhibition_mean" in df.columns:
        out_cols.append("CYP_inhibition_mean")
    else:
        
        df["CYP_inhibition_mean"] = pd.NA
        out_cols.append("CYP_inhibition_mean")

    
    rename_map = {}
    if mapping.get("smiles"): rename_map[mapping["smiles"]] = "smiles"
    if mapping.get("herg"): rename_map[mapping["herg"]] = "hERG"
    if mapping.get("ames"): rename_map[mapping["ames"]] = "Ames"
    if mapping.get("pgp"): rename_map[mapping["pgp"]] = "Pgp"
    

    out_df = df[out_cols].rename(columns=rename_map)

    try:
        out_df.to_csv(args.output, index=False)
    except Exception as e:
        print(f"[Error] Failed to write output CSV: {e}", file=sys.stderr)
        sys.exit(1)

    
    print(f"[OK] Wrote {len(out_df)} rows to: {args.output}")
    print(f"     Columns: {', '.join(out_df.columns)}")
    if cyp_cols:
        print(f"     CYP columns used for mean: {', '.join(cyp_cols)}")

if __name__ == "__main__":
    main()
