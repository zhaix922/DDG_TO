
"""
usage (BBBP):
  python tools/clean_smiles_generic.py \
    --infile outputs/2025-08-29/16-28-57/final_smiles.txt \
    --outdir outputs/2025-08-29/16-28-57\
    --use_rdkit --task bbbp

usage (BACE):
  python tools/clean_smiles_generic.py \
    --infile outputs/2025-09-22/16-12-10/final_smiles.txt \
    --outdir outputs/2025-09-22/16-12-10/\
    --use_rdkit --task bace

"""


import argparse, os, sys
import pandas as pd

SUPPORTED_NUMERIC_COLS = {
    
    "input_sas", "output_sas",
    "input_bbbp_b", "output_bbbp_b",
    "input_bace_b", "output_bace_b",
}

def try_import_rdkit():
    try:
        from rdkit import Chem
        return Chem
    except Exception:
        return None

def has_header_like_smiles_row(first_row):
    if not first_row:
        return False
    cand = str(first_row[0]).strip().lower()
    return cand in {"smiles", "smile", "structure"}

def autodetect_task(cols):
    cols_lower = {c.lower() for c in cols}
    has_bbbp = any(k in cols_lower for k in ["input_bbbp_b","output_bbbp_b"])
    has_bace = any(k in cols_lower for k in ["input_bace_b","output_bace_b"])
    if has_bbbp and not has_bace:
        return "bbbp"
    if has_bace and not has_bbbp:
        return "bace"
    if has_bbbp and has_bace:
        return "mix"
    return "generic"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sep", default=",", help="Separator, default is comma")
    ap.add_argument("--use_rdkit", action="store_true",
        help="Enable RDKit validation and canonicalization (recommended to enable if rdkit is installed)")
    ap.add_argument("--task", choices=["bbbp","bace","mix","generic"],
        help="Explicitly specify dataset type (affects output filename suffix); if not specified, auto-detect")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    with open(args.infile, "r", encoding="utf-8") as f:
        first_line = f.readline()
    first_cells = [c.strip() for c in first_line.split(args.sep)]
    header_exists = has_header_like_smiles_row(first_cells)

    default_cols = ["smiles","input_sas","input_bbbp_b","output_sas","output_bbbp_b",
                    "input_bace_b","output_bace_b"]
    df = pd.read_csv(
        args.infile,
        header=0 if header_exists else None,
        names=None if header_exists else default_cols[:len(first_cells)],
        dtype=str,
        na_values=["", "nan", "NaN", "None", "none", "NULL", "null"],
        sep=args.sep,
        engine="python"
    )

    df.columns = [str(c).strip().lower() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    
    invalid_tokens = {"", "nan", "none", "null"}
    df = df.applymap(lambda x: pd.NA if str(x).strip().lower() in invalid_tokens else x)
    
    if "smiles" not in df.columns:
        print("[ERR] not find 'smiles' column in file. Please check separator --sep or header.", file=sys.stderr)
        sys.exit(1)
    df = df[~df["smiles"].isna()].copy()

    keep_cols = ["smiles"] + [c for c in df.columns if c in SUPPORTED_NUMERIC_COLS]
    df = df[keep_cols].copy()
    
    Chem = try_import_rdkit() if args.use_rdkit else None
    if Chem is not None:
        valid_mask, canon = [], []
        for s in df["smiles"].tolist():
            m = Chem.MolFromSmiles(s)
            if m is None:
                valid_mask.append(False); canon.append(None)
            else:
                valid_mask.append(True)
                canon.append(Chem.MolToSmiles(m, isomericSmiles=True))
        n_invalid = len(valid_mask) - sum(valid_mask)
        if n_invalid:
            print(f"[INFO] RDKit determined invalid SMILES count: {n_invalid}, removing them.")
        df = df[pd.Series(valid_mask, index=df.index)].copy()
        df["smiles"] = canon
    else:
        if args.use_rdkit:
            print("[WARN] RDKit not installed, skipping validation.", file=sys.stderr)
    
    before = len(df)
    df = df.drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    after = len(df)
    print(f"[INFO] Valid SMILES: {after} (before deduplication {before})")

    tag = args.task or autodetect_task(df.columns)
    if tag not in {"bbbp","bace","mix"}:
        tag = "generic"

    cols_to_keep = ["smiles", "output_sas"]
    
    if "output_bbbp_b" in df.columns:
        cols_to_keep.append("output_bbbp_b")
    if "output_bace_b" in df.columns:
        cols_to_keep.append("output_bace_b")
    
    df_out = df[[c for c in cols_to_keep if c in df.columns]].copy()
    
    for c in ["output_sas", "output_bbbp_b", "output_bace_b"]:
        if c in df_out.columns:
            df_out[c] = pd.to_numeric(df_out[c], errors="coerce")
    
    out_smiles = os.path.join(args.outdir, f"valid_smiles_{tag}.csv")
    df_out.to_csv(out_smiles, index=False)
    print(f"[OK] Done：{out_smiles}")

if __name__ == "__main__":
    main()
