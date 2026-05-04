
"""

python tools/RF_cross_predict.py \
  --dataset bbbp \
  --smiles_csv outputs/2025-08-29/16-28-57/valid_smiles_bbbp.csv \
  --rf_model ../data/evaluator/bace_b.joblib \
  --out_csv outputs/2025-08-29/16-28-57/rf_predictions_bbbp.csv


python tools/RF_cross_predict.py \
  --dataset bace \
  --smiles_csv outputs/2025-09-22/16-12-10/valid_smiles_bace.csv \
  --rf_model ../data/evaluator/bbbp_b.joblib \
  --out_csv outputs/2025-09-22/16-12-10/rf_predictions_bace.csv

"""
import os, sys, argparse
import pandas as pd
import numpy as np
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs

def log(m): print(f"[INFO] {m}", flush=True)
def err(m): print(f"[ERR]  {m}", file=sys.stderr, flush=True)


def ecfp4(smiles, nBits=2048, radius=2):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        arr = np.zeros((nBits,), dtype=np.float32)
        return arr, False
    bv = AllChem.GetMorganFingerprintAsBitVect(m, radius=radius, nBits=nBits)
    arr = np.zeros((nBits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr, True

def featurize(smiles_list, nBits=2048, radius=2):
    X = np.zeros((len(smiles_list), nBits), dtype=np.float32)
    mask = np.zeros((len(smiles_list),), dtype=bool)
    for i, s in enumerate(smiles_list):
        X[i], mask[i] = ecfp4(s, nBits=nBits, radius=radius)
    return X, mask

# RF prediction
def predict_rf_probs(model_path, smiles_csv, out_csv, col_name):
    clf = load(model_path)
    df = pd.read_csv(smiles_csv)
    if "smiles" not in df.columns:
        err("Input CSV must contain 'smiles' column"); sys.exit(1)
    X, m = featurize(df["smiles"].tolist())
    prob = np.zeros((len(df),), dtype=np.float32)
    if X.shape[0] > 0:
        p = clf.predict_proba(X)[:,1]
        prob[m] = p
    df[col_name] = prob
    df.to_csv(out_csv, index=False)
    log(f"RF prediction completed, wrote to {out_csv}")
    return out_csv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bbbp","bace"], required=True)
    ap.add_argument("--smiles_csv", required=True)
    ap.add_argument("--rf_model", required=True,
                    help="RF model path (use BACE_RF for BBBP dataset; BBBP_RF for BACE dataset)")
    ap.add_argument("--out_csv", required=True,
                    help="Output RF prediction results")
    args = ap.parse_args()

    if args.dataset == "bbbp":
        col_name = "BACE_activity_prob_RF"
    else:
        col_name = "BBBP_prob_RF"

    predict_rf_probs(args.rf_model, args.smiles_csv, args.out_csv, col_name)

if __name__ == "__main__":
    main()
