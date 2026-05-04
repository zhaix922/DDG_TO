"""
python tools/unify_merge_pareto.py \
  --bbbp_csv admet/final_predict_bbbp.csv \
  --bace_csv  admet/final_predict_bace.csv \
  --out_merged admet/merged_for_pareto.csv \
  --out_front  admet/pareto_front.csv \
  --out_rejects admet/merged_rejects.csv \
  --gate_ge BBBP_prob:0.7,BACE_activity_prob:0.4 \
  --gate_le Ames:0.4,hERG:0.5,CYP_inhibition_mean:0.5,output_sas:4.0 \
  --extra_minimize hERG,Ames,CYP_inhibition_mean,output_sas \
  --within Pgp:0:0.4

"""
import argparse
import pandas as pd
import numpy as np


def uniq(seq):
    return list(dict.fromkeys(seq))

def parse_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []

def parse_within(specs):
    w = {}
    if not specs:
        return w
    for s in specs.split(","):
        s = s.strip()
        if not s:
            continue
        try:
            col, lo, hi = s.split(":")
            w[col.strip()] = (float(lo), float(hi))
        except Exception:
            raise ValueError(f"[within] Failture：{s}，should be col:low:high")
    return w

def window_distance(x, lo, hi):
    if pd.isna(x):
        return np.inf
    if x < lo:
        return lo - x
    if x > hi:
        return x - hi
    return 0.0

def build_objectives(df, maximize_cols, minimize_cols, within_dict):
    objs = []
    names = []

    for c in maximize_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
        v = pd.to_numeric(df[c], errors="coerce").values
        objs.append(-v)  
        names.append(f"(-){c}")

    for c in minimize_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
        v = pd.to_numeric(df[c], errors="coerce").values
        objs.append(v)   
        names.append(f"(+){c}")

    for c, (lo, hi) in within_dict.items():
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
        v = pd.to_numeric(df[c], errors="coerce").values
        d = np.array([window_distance(x, lo, hi) for x in v], dtype=float)
        objs.append(d)   
        names.append(f"[{lo},{hi}]-dist:{c}")

    if not objs:
        raise ValueError("No objective columns specified.")
    X = np.vstack(objs).T  # (N, M)
    return X, names

def pareto_front_indices(X):
    N = X.shape[0]
    dominated = np.zeros(N, dtype=bool)
    for i in range(N):
        if dominated[i]:
            continue
        xi = X[i]
        for j in range(N):
            if i == j or dominated[i]:
                continue
            xj = X[j]
            
            if np.all(xj <= xi) and np.any(xj < xi):
                dominated[i] = True
    return np.where(~dominated)[0]

def secondary_score(X):
    mins = np.nanmin(X, axis=0)
    maxs = np.nanmax(X, axis=0)
    rng = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
    Xn = (X - mins) / rng
    return np.nansum(Xn, axis=1)


def parse_gate_spec(spec: str, op: str):
    res = []
    if not spec:
        return res
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            col, thr = item.split(":")
            res.append((col.strip(), float(thr), op))
        except Exception:
            raise ValueError(f"[gate_{op}] Failure: {item}, should be col:threshold")
    return res

def apply_gate(df: pd.DataFrame, gates, record_reason=True):
    
    if not gates:
        return df.copy(), pd.DataFrame(columns=list(df.columns) + ["why_filtered"])

    mask_keep = pd.Series(True, index=df.index)
    reasons = {i: [] for i in df.index}

    for col, thr, op in gates:
        if col not in df.columns:
            cond = pd.Series(False, index=df.index)
            msg = f"missing:{col}"
        else:
            v = pd.to_numeric(df[col], errors="coerce")
            if op == "ge":
                cond = v >= thr
                msg = f"{col}≥{thr}"
            else:
                cond = v <= thr
                msg = f"{col}≤{thr}"
        fail_idx = df.index[~cond]
        for i in fail_idx:
            reasons[i].append(msg)
        mask_keep &= cond

    kept = df.loc[mask_keep].copy()
    rejected = df.loc[~mask_keep].copy()
    if record_reason and len(rejected) > 0:
        rejected["why_filtered"] = rejected.index.map(lambda i: ";".join(reasons[i]) if reasons[i] else "")
    return kept, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbbp_csv", required=True, help="BBBP→BACE  filtering results")
    ap.add_argument("--bace_csv", required=True, help="BACE→BBBP  filtering results")
    ap.add_argument("--out_merged", required=True, help="Output: unified & merged table (after Gate)")
    ap.add_argument("--out_front",  required=True, help="Output: Pareto front table")
    ap.add_argument("--extra_maximize", default="", help="Comma-separated, additional 'maximize' objective columns")
    ap.add_argument("--extra_minimize", default="", help="Comma-separated, additional 'minimize' objective columns")
    ap.add_argument("--within",        default="", help="Window objectives, format col:low:high, multiple separated by commas")
    ap.add_argument("--gate_ge", default="", help="col:threshold, comma-separated; e.g. BBBP_prob:0.8,BACE_activity_prob:0.3 (≥)")
    ap.add_argument("--gate_le", default="", help="col:threshold, comma-separated; e.g. Ames:0.3,hERG:0.7,CYP_inhibition_mean:0.3,output_sas:4 (≤)")
    ap.add_argument("--out_rejects", default="", help="Output file for samples rejected by Gate (optional)")

    args = ap.parse_args()
    
    df_bbbp = pd.read_csv(args.bbbp_csv)
    req_bbbp = {"smiles", "BACE_activity_prob_RF", "output_bbbp_b"}
    if not req_bbbp.issubset(df_bbbp.columns):
        raise ValueError(f"BBBP CSV must contain columns: {req_bbbp}")
    df_bbbp = df_bbbp.rename(columns={
        "BACE_activity_prob_RF": "BACE_activity_prob",
        "output_bbbp_b": "BBBP_prob"
    })
    df_bbbp["source"] = "BBBP"

    df_bace = pd.read_csv(args.bace_csv)
    req_bace = {"smiles", "BBBP_prob_RF", "output_bace_b"}
    if not req_bace.issubset(df_bace.columns):
        raise ValueError(f"BACE CSV must contain columns: {req_bace}")
    df_bace = df_bace.rename(columns={
        "BBBP_prob_RF": "BBBP_prob",
        "output_bace_b": "BACE_activity_prob"
    })
    df_bace["source"] = "BACE"
    
    maximize_cols_base = ["BACE_activity_prob", "BBBP_prob"]
    minimize_cols_base = ["output_sas"]
    maximize_cols = uniq(maximize_cols_base + parse_list(args.extra_maximize))
    minimize_cols = uniq(minimize_cols_base + parse_list(args.extra_minimize))
    within_dict   = parse_within(args.within)

    extra_goal_cols = set(maximize_cols + minimize_cols + list(within_dict.keys()))
    
    for df in (df_bbbp, df_bace):
        if "output_sas" not in df.columns:
            df["output_sas"] = pd.NA
        for c in extra_goal_cols:
            if c not in df.columns:
                df[c] = pd.NA  
    
    base_cols = ["smiles", "BACE_activity_prob", "BBBP_prob", "output_sas", "source"]
    goal_only_cols = [c for c in sorted(extra_goal_cols) if c not in base_cols]
    keep_cols = base_cols + goal_only_cols
    df_bbbp = df_bbbp[keep_cols]
    df_bace  = df_bace[keep_cols]
    merged = pd.concat([df_bbbp, df_bace], axis=0, ignore_index=True)
    merged = merged.loc[:, ~merged.columns.duplicated()]

    gates = []
    gates += parse_gate_spec(args.gate_ge, "ge")
    gates += parse_gate_spec(args.gate_le, "le")
    merged_gated, rejects = apply_gate(merged, gates)
    
    merged_gated.to_csv(args.out_merged, index=False)
    print(f"[INFO] Merge + Gate completed: original {len(merged)} → passed {len(merged_gated)}; output {args.out_merged}")
    if args.out_rejects and len(rejects) > 0:
        rejects.to_csv(args.out_rejects, index=False)
        print(f"[INFO] Output Gate rejected samples: {args.out_rejects}, total {len(rejects)}")

    X, names = build_objectives(merged_gated, maximize_cols, minimize_cols, within_dict)
    valid_mask = ~np.isnan(X).any(axis=1)
    data_valid = merged_gated.loc[valid_mask].reset_index(drop=True)
    X_valid = X[valid_mask]
    if len(data_valid) == 0:
        raise SystemExit("[ERR] Objective columns contain missing values, and no valid samples remain after cleaning. Please check column names or complete the data.")
    
    idx = pareto_front_indices(X_valid)
    front = data_valid.iloc[idx].copy()
    front["pareto_sec_score(less_better)"] = secondary_score(X_valid[idx])
    front = front.sort_values("pareto_sec_score(less_better)").reset_index(drop=True)
    
    front.to_csv(args.out_front, index=False)
    print(f"[INFO] Pareto completed: valid {len(data_valid)}, front {len(front)}, output {args.out_front}")
    if len(front) > 0:
        cols_preview = ["smiles","BACE_activity_prob","BBBP_prob","output_sas","source","pareto_sec_score(less_better)"]
        cols_preview = [c for c in cols_preview if c in front.columns]
        print("[INFO] Preview:")
        print(front[cols_preview].head(5))

if __name__ == "__main__":
    main()
