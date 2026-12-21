"""Verificação antes do NSGA: a rede adversarial responde a (λ1, λ2) como esperado?

Treina a rede adversarial (uma cabeça por atributo sensível, cada uma com o seu λ) no conjunto de
AJUSTE de uma dobra externa e mede, na VALIDAÇÃO, o desempenho e a equidade marginal (por atributo)
e interseccional, numa grade de (λ1, λ2) com algumas sementes. O teste da dobra não é usado.

Uso:
    python scripts/check_adversarial_lambdas.py --dataset compas_v2 --fold 0 --seeds 42 43 44
Saída: tabela no terminal e CSV em --out (padrão runs/checks/adversarial_<base>_fold<k>.csv).
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scripts.run_experiments as rx  # noqa: E402
from utils.bias_metrics import calculate_model_fairness_metrics  # noqa: E402
from utils.fair_networks import AdversarialFairMLPClassifier  # noqa: E402
from utils.splits import validation_split  # noqa: E402

GRID = [0.0, 0.5, 2.0, 8.0]


def max_aaod(y_true, y_pred, groups, fav):
    _, agg = calculate_model_fairness_metrics(
        y_true=pd.Series(y_true).reset_index(drop=True), y_pred=pd.Series(y_pred),
        groups_series=pd.Series(groups).reset_index(drop=True).astype(str), favorable_val=fav,
        min_ref_n=30, undefined_as_nan=True)
    return agg["max_aaod"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="compas_v2")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rx.load_registry("thesis")
    attrs = rx.EXPERIMENT_CONFIG[args.dataset]["attr_combinations"][0]
    prep = rx.prepare_dataset(args.dataset, attrs)
    X, y, fav = prep["X"], prep["y"], prep["favorable_encoded"]
    train_idx, _test_idx = prep["splits"][args.fold]          # o teste não é usado aqui
    fit_idx, val_idx = validation_split(train_idx, y.to_numpy(), prep["groups"].to_numpy())
    print(f"{args.dataset} {attrs} dobra {args.fold}: ajuste {len(fit_idx)}, validação {len(val_idx)}")

    X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx].reset_index(drop=True)
    g_val = prep["groups"].iloc[val_idx].reset_index(drop=True)
    big = len(X_fit) > 200_000

    rows = []
    for seed, (l1, l2) in itertools.product(args.seeds, itertools.product(GRID, GRID)):
        t0 = time.time()
        pre = rx.build_preprocessor(X_fit, prep["feature_cols"], sensitive_cols=attrs,
                                    pass_sensitive=True, impute_numeric=prep["impute_numeric"])
        clf = AdversarialFairMLPClassifier(
            hidden_dims=(128, 64), lr=0.001, epochs=args.epochs, batch_size=1024 if big else 256,
            lambda_adv=[l1, l2], num_sensitive_attrs=len(attrs), sensitive_dims_list=prep["sens_dims"],
            random_state=seed + args.fold)
        pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_fit, y_fit)
        proba = pipe.predict_proba(X_val)[:, list(clf.classes_).index(fav)]
        pred = np.where(proba >= 0.5, fav, 1 - fav)
        row = {"seed": seed, "lambda_1": l1, "lambda_2": l2,
               "auroc": roc_auc_score((y_val == fav).astype(int), proba),
               "taxa_favoravel": float((pred == fav).mean()),
               "max_aaod_interseccional": max_aaod(y_val, pred, g_val, fav)}
        for a in attrs:
            row[f"max_aaod_{a}"] = max_aaod(y_val, pred, X_val[a].to_numpy(), fav)
        row["segundos"] = round(time.time() - t0, 1)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    df = pd.DataFrame(rows)
    out = args.out or os.path.join("runs", "checks", f"adversarial_{args.dataset}_fold{args.fold}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    num = [c for c in df.columns if c not in ("seed", "lambda_1", "lambda_2", "segundos")]
    summary = df.groupby(["lambda_1", "lambda_2"])[num].agg(["mean", "std"]).round(3)
    print(summary.to_string())
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
