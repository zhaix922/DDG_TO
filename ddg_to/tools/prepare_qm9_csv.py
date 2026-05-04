"""
  python tools/prepare_qm9_csv.py --targets homo
  python tools/prepare_qm9_csv.py --targets mu --limit 200 --debug
"""

import os, sys, csv, gzip, argparse, traceback
from pathlib import Path
import numpy as np

from rdkit.Chem import Descriptors
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
rdBase.DisableLog('rdApp.error')

from torch_geometric.datasets import QM9
import deepchem as dc 


# SA
def _import_sa():
    here = Path(__file__).resolve()
    repo_root = here.parents[1]  # ddg_to/
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from metrics.property_metric import calculateScore as sa_score
        print("[LOG] SA：metrics.property_metric.calculateScore")
        return sa_score
    except Exception:
        pass
    try:
        import importlib.util
        pm_path = repo_root / "metrics" / "property_metric.py"
        print("[LOG] Try to load:", pm_path)
        spec = importlib.util.spec_from_file_location("property_metric", pm_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        print("[LOG] SA：property_metric.calculateScore")
        return module.calculateScore
    except Exception as e:
        print("[ERR] Unable to load SA function:", e)
        raise


# SC
def calc_sc_from_dehydrogenated(mol_no_h: Chem.Mol, debug=False) -> float:
    def _calc(mobj):
        
        try:
            return float(rdMolDescriptors.CalcBertzCT(mobj))
        except AttributeError:
            
            return float(Descriptors.BertzCT(mobj))

    def _try(mobj, label):
        try:
            return _calc(mobj), None
        except Exception as e:
            return None, (label, e)
    
    sc, err = _try(mol_no_h, "direct")
    if sc is not None:
        return sc
    
    try:
        smi = Chem.MolToSmiles(mol_no_h, canonical=True)
        m2 = Chem.MolFromSmiles(smi)
        if m2 is not None:
            sc, err = _try(m2, "SmilesRoundtrip")
            if sc is not None:
                return sc
    except Exception as e:
        err = ("SmilesRoundtrip(exception)", e)
    
    try:
        m3 = Chem.MolFromSmiles(Chem.MolToSmiles(mol_no_h, canonical=True))
        if m3 is not None:
            Chem.Kekulize(m3, clearAromaticFlags=True)
            Chem.SanitizeMol(m3, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL)
            sc, err = _try(m3, "Kekulize+SanitizeAll")
            if sc is not None:
                return sc
    except Exception as e:
        err = ("Kekulize+SanitizeAll(exception)", e)

    if debug:
        print(f"[WARN] CalcBertzCT(dehydrogenated) all fallbacks failed, using 0.0. Last stage: {err[0]}; Error: {repr(err[1])}")
    return 0.0


def load_qm9_from_deepchem():
     
    tasks, datasets, _ = dc.molnet.load_qm9(featurizer='Raw', splitter=None)
    X_list, Y_list = [], []
    for ds in datasets:
        X_list.append(ds.X)  # RDKit Mol
        Y_list.append(ds.y)  # [N, num_tasks]
    X = np.concatenate(X_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)
    return tasks, X, Y, True  # is_mol=True


def load_qm9_from_pyg():
    
    ds = QM9(root='datasets/QM9')
    
    tasks = ['mu','alpha','homo','lumo','gap','r2','zpve','U0','U','H','G','Cv']
    smiles, values = [], []
    for i in range(len(ds)):
        d = ds[i]
        smi = getattr(d, 'smiles', None)
        if smi is None:
            raise RuntimeError("PyG.QM9 suggest --source deepchem")
        smiles.append(smi)
        values.append(d.y.view(-1).detach().cpu().numpy()[:len(tasks)])
    X = smiles
    Y = np.asarray(values, dtype=float)
    return tasks, X, Y, False  # is_mol=False


def main():
    print("[LOG] start prepare_qm9_csv.py ...")
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="",
                    help="eg:homo / mu,alpha,gap")
    ap.add_argument("--source", default="deepchem", choices=["deepchem","pyg"],
                    help="source (default deepchem)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process first N samples (for debugging/smoke test)")
    ap.add_argument("--debug", action="store_true",
                    help="print exception warnings but do not stop")
    args = ap.parse_args()
    print("[LOG] parameters:", vars(args))

    # <repo_root>/data/raw/qm9.csv.gz
    here = Path(__file__).resolve()
    repo_root = here.parents[2]   # ddg_to/
    out_dir = repo_root / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qm9.csv.gz"
    print("[LOG] output directory:", out_dir)
    
    SA_SCORE = _import_sa()
    
    try:
        if args.source == "deepchem":
            print("[LOG] using deepchem to load QM9 ...")
            tasks, X, Y, is_mol = load_qm9_from_deepchem()
        else:
            print("[LOG] using PyG to load QM9 ...")
            tasks, X, Y, is_mol = load_qm9_from_pyg()
        print("[LOG] loaded: num samples =", len(X), ", properties =", tasks)
    except Exception:
        print("[ERR] failed to load QM9:")
        traceback.print_exc()
        sys.exit(1)
    
    if args.targets.strip():
        sel = [t.strip() for t in args.targets.split(",") if t.strip()]
        idx = [tasks.index(t) for t in sel]
        Y = Y[:, idx]
        tasks = sel
        print("[LOG] selected properties:", tasks)
    
    try:
        test_mol = X[0] if is_mol else Chem.MolFromSmiles(X[0])
        Chem.SanitizeMol(test_mol)
        test_mol_no_h = Chem.RemoveHs(test_mol)
        _sa = float(SA_SCORE(test_mol_no_h))
        _sc = float(calc_sc_from_dehydrogenated(test_mol_no_h, debug=args.debug))
        _smi = Chem.MolToSmiles(test_mol_no_h)
        print("[DEBUG] smoke SA/SC/SMILES(noH):", _sa, _sc, _smi)
    except Exception:
        print("[WARN] smoke test failed, but continue:")
        traceback.print_exc()

    # debug
    N = len(X) if args.limit <= 0 else min(args.limit, len(X))
    kept, bad = 0, 0
    print("[LOG] writing file:", out_path)
    with gzip.open(out_path, "wt", newline="") as f:
        writer = csv.writer(f)
        header = ["smiles","SA","SC"] + tasks
        writer.writerow(header)

        for i in range(N):
            try:
                if is_mol:
                    mol = X[i]
                    if mol is None:
                        bad += 1
                        continue
                else:
                    mol = Chem.MolFromSmiles(X[i])
                    if mol is None:
                        bad += 1
                        continue
                
                Chem.SanitizeMol(mol)
                mol_no_h = Chem.RemoveHs(mol)

                sa = float(SA_SCORE(mol_no_h))
                sc = float(calc_sc_from_dehydrogenated(mol_no_h, debug=args.debug))
                smi = Chem.MolToSmiles(mol_no_h)

                vals = list(map(float, np.asarray(Y[i]).ravel().tolist()))
                writer.writerow([smi, sa, sc] + vals)
                kept += 1
            except Exception:
                bad += 1
                if args.debug:
                    print(f"[WARN] failed to write sample #{i}, skipping:")
                    traceback.print_exc()
                continue
    print(f"[OK] write completed: {out_path}")
    print(f"[OK] columns: ['smiles','SA','SC'] + {tasks}")
    print(f"[OK] succeeded {kept} samples; skipped {bad} samples (limit={N})")


if __name__ == "__main__":
    main()
