"""
python tools/filter_by_threshold.py \
  --in_csv outputs/2025-08-29/16-28-57/rf_predictions_bbbp.csv \
  --out_csv outputs/2025-08-29/16-28-57/rf_predictions_bbbp_thr0.5.csv \
  --col BACE_activity_prob_RF \
  --threshold 0.5

python tools/filter_by_threshold.py \
  --in_csv outputs/2025-09-22/16-12-10/rf_predictions_bace.csv \
  --out_csv outputs/2025-09-22/16-12-10/rf_predictions_bace_thr0.7.csv \
  --col BBBP_prob_RF \
  --threshold 0.7  
"""
import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="Input prediction results CSV")
    ap.add_argument("--out_csv", required=True, help="Output filtered results CSV")
    ap.add_argument("--col", required=True, help="Probability column name, e.g., BACE_activity_prob_RF or BBBP_prob_RF")
    ap.add_argument("--threshold", type=float, default=0.5, help="Filtering threshold, default is 0.5")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if args.col not in df.columns:
        raise ValueError(f"Input file does not contain column: {args.col}")

    df_sel = df[df[args.col] >= args.threshold].reset_index(drop=True)
    df_sel.to_csv(args.out_csv, index=False)

    print(f"[INFO] Input {len(df)} rows, threshold {args.threshold} → Output {len(df_sel)} rows")
    if len(df_sel) > 0:
        print("[INFO] Top3:")
        print(df_sel[[args.col]].head(3))

if __name__ == "__main__":
    main()
