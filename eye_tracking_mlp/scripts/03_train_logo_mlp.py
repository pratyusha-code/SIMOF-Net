# #!/usr/bin/env python3
# from pathlib import Path
# import argparse, json, random, csv
# import numpy as np
# import yaml
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix
# import torch
# from torch import nn
# from torch.utils.data import DataLoader, TensorDataset

# CACHE_ROOT = Path("/path/to/work_dir/cvip_eye_tracking_mlp_cache")
# RESULTS_ROOT = Path("/path/to/work_dir/cvip_eye_tracking_mlp_results")
# HERE = Path(__file__).resolve().parents[1]

# def seed_all(seed):
#     random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)

# class MultiBranchMLP(nn.Module):
#     def __init__(self, dims, emb=32, dropout=0.3, nclasses=9):
#         super().__init__()
#         self.mods = list(dims)
#         self.encoders = nn.ModuleDict({
#             m: nn.Sequential(
#                 nn.Linear(dims[m], 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
#                 nn.Linear(64, emb), nn.GELU()
#             ) for m in self.mods
#         })
#         fusion_in = emb * len(self.mods)
#         self.head = nn.Sequential(
#             nn.Linear(fusion_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
#             nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout),
#             nn.Linear(64, nclasses)
#         )
#     def forward(self, xs):
#         z = [self.encoders[m](xs[m]) for m in self.mods]
#         return self.head(torch.cat(z, dim=1))

# def choose_val_subject(train_subjects, fold_idx, nval=1):
#     s = sorted(train_subjects)
#     if nval <= 0 or len(s) <= nval:
#         raise ValueError("Not enough subjects for subject-disjoint validation")
#     start = fold_idx % len(s)
#     ordered = s[start:] + s[:start]
#     return set(ordered[:nval])

# def to_loader(Xs, y, batch, shuffle, workers):
#     tensors = [torch.tensor(Xs[m], dtype=torch.float32) for m in Xs]
#     ds = TensorDataset(*tensors, torch.tensor(y, dtype=torch.long))
#     return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers)

# def batch_to_dict(batch, mods, device):
#     xs = {m: batch[i].to(device) for i,m in enumerate(mods)}
#     y = batch[-1].to(device)
#     return xs,y

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--session", choices=["A","B"], required=True)
#     ap.add_argument("--experiment", required=True)
#     ap.add_argument("--seed", type=int, default=None)
#     args = ap.parse_args()

#     exps = yaml.safe_load((HERE/"configs/experiments.yaml").read_text())["experiments"]
#     cfg = yaml.safe_load((HERE/"configs/train.yaml").read_text())
#     if args.experiment not in exps:
#         raise SystemExit(f"Unknown experiment {args.experiment}")
#     mods = exps[args.experiment]["modalities"]
#     seed = cfg["seed"] if args.seed is None else args.seed
#     seed_all(seed)

#     cache = CACHE_ROOT/f"session_{args.session}"/"aligned_samples.npz"
#     if not cache.exists():
#         raise SystemExit(f"Missing cache: {cache}. Run 02_build_aligned_cache.py first.")
#     z = np.load(cache, allow_pickle=False)
#     missing = [m for m in mods if f"X__{m}" not in z.files]
#     if missing:
#         raise SystemExit(f"Missing modalities in cache: {missing}. Available: {[k[3:] for k in z.files if k.startswith('X__')]}")

#     subjects = z["subjects"].astype(str)
#     y = z["y"].astype(np.int64)
#     X = {m:z[f"X__{m}"].astype(np.float32) for m in mods}

#     # Keep only rows complete for all requested modalities.
#     good = np.ones(len(y), dtype=bool)
#     for m in mods:
#         good &= np.isfinite(X[m]).all(axis=1)
#     subjects = subjects[good]; y = y[good]
#     X = {m:v[good] for m,v in X.items()}

#     unique_subjects = sorted(np.unique(subjects))
#     if len(unique_subjects) < 3:
#         raise SystemExit("Need at least 3 subjects for outer LOGO + subject-disjoint validation")

#     device = torch.device("cuda" if torch.cuda.is_available() and cfg["device"]=="auto" else "cpu")
#     outdir = RESULTS_ROOT/f"session_{args.session}"/args.experiment/f"seed_{seed}"
#     outdir.mkdir(parents=True, exist_ok=True)

#     fold_rows = []
#     all_true, all_pred = [], []

#     for fold_idx, test_subj in enumerate(unique_subjects):
#         remaining = [s for s in unique_subjects if s != test_subj]
#         val_subjs = choose_val_subject(remaining, fold_idx, cfg["validation_subjects"])
#         train_subjs = set(remaining) - val_subjs

#         tr = np.isin(subjects, list(train_subjs))
#         va = np.isin(subjects, list(val_subjs))
#         te = subjects == test_subj

#         scalers = {}
#         Xtr, Xva, Xte = {}, {}, {}
#         for m in mods:
#             sc = StandardScaler().fit(X[m][tr])
#             scalers[m] = sc
#             Xtr[m] = sc.transform(X[m][tr]).astype(np.float32)
#             Xva[m] = sc.transform(X[m][va]).astype(np.float32)
#             Xte[m] = sc.transform(X[m][te]).astype(np.float32)

#         dims = {m:Xtr[m].shape[1] for m in mods}
#         model = MultiBranchMLP(dims, emb=cfg["embedding_dim"], dropout=cfg["dropout"], nclasses=cfg["num_classes"]).to(device)

#         counts = np.bincount(y[tr], minlength=cfg["num_classes"]).astype(np.float32)
#         weights = np.zeros_like(counts)
#         nz = counts > 0
#         weights[nz] = counts.sum() / (cfg["num_classes"] * counts[nz])
#         criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
#         opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

#         tr_loader = to_loader(Xtr, y[tr], cfg["batch_size"], True, cfg["num_workers"])
#         va_loader = to_loader(Xva, y[va], cfg["batch_size"], False, cfg["num_workers"])
#         te_loader = to_loader(Xte, y[te], cfg["batch_size"], False, cfg["num_workers"])

#         best_state, best_f1, bad = None, -1.0, 0
#         for epoch in range(cfg["max_epochs"]):
#             model.train()
#             for batch in tr_loader:
#                 xs_b, y_b = batch_to_dict(batch, mods, device)
#                 opt.zero_grad(set_to_none=True)
#                 loss = criterion(model(xs_b), y_b)
#                 loss.backward()
#                 opt.step()

#             model.eval()
#             vy, vp = [], []
#             with torch.no_grad():
#                 for batch in va_loader:
#                     xs_b, y_b = batch_to_dict(batch, mods, device)
#                     pred = model(xs_b).argmax(1)
#                     vy.extend(y_b.cpu().numpy()); vp.extend(pred.cpu().numpy())
#             vf1 = f1_score(vy, vp, average="macro", zero_division=0)
#             if vf1 > best_f1 + 1e-6:
#                 best_f1 = vf1
#                 best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
#                 bad = 0
#             else:
#                 bad += 1
#                 if bad >= cfg["patience"]:
#                     break

#         model.load_state_dict(best_state)
#         model.eval()
#         ty,tp = [],[]
#         with torch.no_grad():
#             for batch in te_loader:
#                 xs_b, y_b = batch_to_dict(batch, mods, device)
#                 pred = model(xs_b).argmax(1)
#                 ty.extend(y_b.cpu().numpy()); tp.extend(pred.cpu().numpy())

#         row = {
#             "fold": fold_idx, "test_subject": test_subj,
#             "val_subjects": ",".join(sorted(val_subjs)),
#             "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
#             "accuracy": accuracy_score(ty,tp),
#             "macro_f1": f1_score(ty,tp,average="macro",zero_division=0),
#             "balanced_accuracy": balanced_accuracy_score(ty,tp),
#             "best_val_macro_f1": best_f1
#         }
#         fold_rows.append(row)
#         all_true.extend(ty); all_pred.extend(tp)
#         print(f"[{args.session}][{args.experiment}] fold {fold_idx+1}/{len(unique_subjects)} test={test_subj} F1={row['macro_f1']:.4f}")

#     with (outdir/"fold_metrics.csv").open("w", newline="") as f:
#         w = csv.DictWriter(f, fieldnames=fold_rows[0].keys())
#         w.writeheader(); w.writerows(fold_rows)

#     summary = {
#         "session": args.session, "experiment": args.experiment, "modalities": mods, "seed": seed,
#         "n_subjects": len(unique_subjects), "n_samples": len(y),
#         "mean_fold_accuracy": float(np.mean([r["accuracy"] for r in fold_rows])),
#         "std_fold_accuracy": float(np.std([r["accuracy"] for r in fold_rows])),
#         "mean_fold_macro_f1": float(np.mean([r["macro_f1"] for r in fold_rows])),
#         "std_fold_macro_f1": float(np.std([r["macro_f1"] for r in fold_rows])),
#         "pooled_accuracy": float(accuracy_score(all_true,all_pred)),
#         "pooled_macro_f1": float(f1_score(all_true,all_pred,average="macro",zero_division=0)),
#         "pooled_balanced_accuracy": float(balanced_accuracy_score(all_true,all_pred)),
#     }
#     (outdir/"summary.json").write_text(json.dumps(summary, indent=2))
#     (outdir/"classification_report.txt").write_text(classification_report(all_true,all_pred,zero_division=0))
#     np.savetxt(outdir/"confusion_matrix.csv", confusion_matrix(all_true,all_pred), delimiter=",", fmt="%d")
#     print(json.dumps(summary, indent=2))

# if __name__ == "__main__":
#     main()





#!/usr/bin/env python3
from pathlib import Path
import argparse, json, csv, yaml
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight


CACHE_ROOT = Path("/path/to/work_dir/cvip_eye_tracking_mlp_cache")
RESULTS_ROOT = Path("/path/to/work_dir/cvip_eye_tracking_mlp_results_sklearn")
HERE = Path(__file__).resolve().parents[1]


def choose_val_subject(train_subjects, fold_idx, nval=1):
    s = sorted(train_subjects)
    start = fold_idx % len(s)
    ordered = s[start:] + s[:start]
    return set(ordered[:nval])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", choices=["A", "B"], required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    exps = yaml.safe_load((HERE / "configs/experiments.yaml").read_text())["experiments"]

    if args.experiment not in exps:
        raise SystemExit(f"Unknown experiment: {args.experiment}")

    mods = exps[args.experiment]["modalities"]

    cache = CACHE_ROOT / f"session_{args.session}" / "aligned_samples.npz"
    if not cache.exists():
        raise SystemExit(f"Missing cache: {cache}")

    z = np.load(cache, allow_pickle=False)

    missing = [m for m in mods if f"X__{m}" not in z.files]
    if missing:
        raise SystemExit(
            f"Missing modalities in cache: {missing}. "
            f"Available: {[k[3:] for k in z.files if k.startswith('X__')]}"
        )

    subjects = z["subjects"].astype(str)
    y = z["y"].astype(np.int64)

    X_parts = []
    for m in mods:
        X_parts.append(z[f"X__{m}"].astype(np.float32))

    X = np.concatenate(X_parts, axis=1)

    good = np.isfinite(X).all(axis=1)
    X = X[good]
    y = y[good]
    subjects = subjects[good]

    unique_subjects = sorted(np.unique(subjects))

    outdir = RESULTS_ROOT / f"session_{args.session}" / args.experiment / f"seed_{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    all_true = []
    all_pred = []

    for fold_idx, test_subj in enumerate(unique_subjects):
        remaining = [s for s in unique_subjects if s != test_subj]
        val_subjs = choose_val_subject(remaining, fold_idx, nval=1)
        train_subjs = set(remaining) - val_subjs

        tr = np.isin(subjects, list(train_subjs))
        va = np.isin(subjects, list(val_subjs))
        te = subjects == test_subj

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[tr])
        X_val = scaler.transform(X[va])
        X_test = scaler.transform(X[te])

        y_train = y[tr]
        y_val = y[va]
        y_test = y[te]

        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=32,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=False,
            random_state=args.seed + fold_idx,
            verbose=False,
        )

        clf.fit(X_train, y_train, sample_weight=sample_weight)

        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)

        pred = clf.predict(X_test)

        row = {
            "fold": fold_idx,
            "test_subject": test_subj,
            "val_subjects": ",".join(sorted(val_subjs)),
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_test": int(te.sum()),
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "val_macro_f1": float(val_f1),
        }

        fold_rows.append(row)
        all_true.extend(y_test.tolist())
        all_pred.extend(pred.tolist())

        print(
            f"[{args.session}][{args.experiment}] "
            f"fold {fold_idx+1}/{len(unique_subjects)} "
            f"test={test_subj} F1={row['macro_f1']:.4f}"
        )

    with (outdir / "fold_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fold_rows[0].keys())
        writer.writeheader()
        writer.writerows(fold_rows)

    summary = {
        "session": args.session,
        "experiment": args.experiment,
        "modalities": mods,
        "seed": args.seed,
        "n_subjects": int(len(unique_subjects)),
        "n_samples": int(len(y)),
        "mean_fold_accuracy": float(np.mean([r["accuracy"] for r in fold_rows])),
        "std_fold_accuracy": float(np.std([r["accuracy"] for r in fold_rows])),
        "mean_fold_macro_f1": float(np.mean([r["macro_f1"] for r in fold_rows])),
        "std_fold_macro_f1": float(np.std([r["macro_f1"] for r in fold_rows])),
        "pooled_accuracy": float(accuracy_score(all_true, all_pred)),
        "pooled_macro_f1": float(f1_score(all_true, all_pred, average="macro", zero_division=0)),
        "pooled_balanced_accuracy": float(balanced_accuracy_score(all_true, all_pred)),
        "backend": "sklearn_MLPClassifier",
    }

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    (outdir / "classification_report.txt").write_text(
        classification_report(all_true, all_pred, zero_division=0)
    )
    np.savetxt(
        outdir / "confusion_matrix.csv",
        confusion_matrix(all_true, all_pred),
        delimiter=",",
        fmt="%d",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()