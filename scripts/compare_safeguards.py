"""Compara salvaguardas contra soluções triviais na busca por (λ1, λ2) da rede adversarial.

Problema (verificação no COMPAS, 21/12/2026): com λ alto a rede passa a predizer o desfecho
favorável para todos; as métricas de equidade vão a zero sem que o modelo seja mais justo, e essas
soluções entrariam na fronteira de Pareto.

Salvaguardas comparadas (todas medidas na VALIDAÇÃO; o teste não é usado):
  nenhuma          limiar 0,5; desempenho = AUROC
  limiar           limiar escolhido na validação (maior acurácia balanceada); desempenho = AUROC
  descarte         limiar 0,5; soluções colapsadas (taxa de predição favorável > 99% ou < 1% em
                   alguma semente) saem da fronteira
  metrica          limiar 0,5; desempenho = acurácia balanceada (penaliza predizer uma classe só)
  pesos            pesos de classe balanceados no treino; limiar 0,5; desempenho = AUROC
  limiar+descarte  as duas combinadas

As redes são treinadas uma vez por (pesos de classe, semente, λ1, λ2); as salvaguardas que não
mudam o treino são aplicadas sobre as mesmas probabilidades preditas, então as diferenças entre
elas vêm só da salvaguarda. Objetivos da fronteira: desempenho (maior) e Max AAOD de cada atributo
(menor), com média das sementes por par (λ1, λ2).

Uso:
    python scripts/compare_safeguards.py --dataset compas_v2 --fold 0 --seeds 42 43 44
    python scripts/compare_safeguards.py --dataset srag_v2 --sample 100000   # amostra estratificada
    python scripts/compare_safeguards.py --dataset srag_v2 --sample 100000 --grid log
Saídas em runs/checks/: probabilidades (parquet, reaproveitadas com --reuse), métricas por
solução (CSV) e resumo por salvaguarda (CSV).
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scripts.run_experiments as rx  # noqa: E402
from utils.bias_metrics import calculate_model_fairness_metrics  # noqa: E402
from utils.fair_networks import AdversarialFairMLPClassifier  # noqa: E402
from utils.pareto import hypervolume_3d, pareto_mask  # noqa: E402
from utils.splits import validation_split  # noqa: E402

GRIDS = {
    # Grade da primeira comparação (21/12/2026).
    "linear": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    # Escala logarítmica (22/12/2026): na grade linear, com desfecho desfavorável raro, 41% a 92%
    # dos pares colapsaram mesmo com o limiar (AUROC ~0,5). A grade log desce até 0,001 para achar,
    # em cada base, o λ a partir do qual a rede colapsa, e vai até 8 para manter o extremo mais
    # justo nas bases balanceadas (no COMPAS, parar em 1 elevou o menor Max AAOD de 0,107 a 0,141).
    "log": [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 8.0],
}
COLLAPSE = 0.99          # taxa de predição de uma classe acima disso = solução colapsada
SAFEGUARDS = {           # nome: (pesos de classe, limiar na validação, descarte, métrica)
    "nenhuma":         (None, False, False, "auroc"),
    "limiar":          (None, True, False, "auroc"),
    "descarte":        (None, False, True, "auroc"),
    "metrica":         (None, False, False, "bal_acc"),
    "pesos":           ("balanced", False, False, "auroc"),
    "limiar+descarte": (None, True, True, "auroc"),
}


def max_aaod(y_true, y_pred, groups, fav=1):
    _, agg = calculate_model_fairness_metrics(
        y_true=pd.Series(y_true), y_pred=pd.Series(y_pred), groups_series=pd.Series(groups).astype(str),
        favorable_val=fav, min_ref_n=30, undefined_as_nan=True)
    return agg["max_aaod"]


def best_threshold(y, p):
    """Limiar que maximiza a acurácia balanceada na validação (equivale ao índice J de Youden)."""
    cands = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    scores = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(scores))])


def _fit_one(X_fit, y_fit, X_val, prep, attrs, cw, seed, l1, l2, fold, epochs, threads):
    """Treina uma rede e devolve a probabilidade do desfecho favorável na validação."""
    import torch
    torch.set_num_threads(threads)
    big = len(X_fit) > 200_000
    pre = rx.build_preprocessor(X_fit, prep["feature_cols"], sensitive_cols=attrs,
                                pass_sensitive=True, impute_numeric=prep["impute_numeric"])
    clf = AdversarialFairMLPClassifier(
        hidden_dims=(128, 64), lr=0.001, epochs=epochs, batch_size=1024 if big else 256,
        lambda_adv=[l1, l2], num_sensitive_attrs=len(attrs), sensitive_dims_list=prep["sens_dims"],
        random_state=seed + fold, class_weight=cw)
    pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_fit, y_fit)
    return pipe.predict_proba(X_val)[:, list(clf.classes_).index(1)]


def train_grid(args, prep, attrs, fit_idx, val_idx):
    from joblib import Parallel, delayed
    X, y = prep["X"], prep["y"]
    X_fit, y_fit, X_val = X.iloc[fit_idx], y.iloc[fit_idx], X.iloc[val_idx]
    small = {k: prep[k] for k in ("feature_cols", "impute_numeric", "sens_dims")}
    cws = sorted({v[0] for v in SAFEGUARDS.values()}, key=str)
    grid = GRIDS[args.grid]
    combos = list(itertools.product(cws, args.seeds, grid, grid))
    threads = max(1, args.threads)
    t0 = time.time()
    print(f"  {len(combos)} redes, {args.jobs} em paralelo x {threads} threads", flush=True)
    probas = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(_fit_one)(X_fit, y_fit, X_val, small, attrs, cw, seed, l1, l2, args.fold, args.epochs, threads)
        for cw, seed, l1, l2 in combos)
    print(f"  treino da grade: {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame({"pesos": [str(c[0]) for c in combos], "seed": [c[1] for c in combos],
                         "lambda_1": [c[2] for c in combos], "lambda_2": [c[3] for c in combos],
                         "proba": probas})


def evaluate(probs, y_val, attr_vals, g_val, attrs):
    rows = []
    for name, (cw, use_thr, discard, metric) in SAFEGUARDS.items():
        sub = probs[probs["pesos"] == str(cw)]
        for r in sub.itertuples():
            p = np.asarray(r.proba)
            thr = best_threshold(y_val, p) if use_thr else 0.5
            pred = (p >= thr).astype(int)
            fav = pred.mean()
            row = {"salvaguarda": name, "seed": r.seed, "lambda_1": r.lambda_1, "lambda_2": r.lambda_2,
                   "limiar": thr, "taxa_favoravel": fav, "colapsada": bool(fav > COLLAPSE or fav < 1 - COLLAPSE),
                   "auroc": roc_auc_score(y_val, p), "bal_acc": balanced_accuracy_score(y_val, pred),
                   "recall_desfav": float(((pred == 0) & (y_val == 0)).sum() / max((y_val == 0).sum(), 1)),
                   "max_aaod_interseccional": max_aaod(y_val, pred, g_val)}
            for a in attrs:
                row[f"max_aaod_{a}"] = max_aaod(y_val, pred, attr_vals[a])
            row["desempenho"] = row[metric]
            row["descarta"] = discard
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(sol, attrs):
    obj = ["desempenho"] + [f"max_aaod_{a}" for a in attrs]
    out = []
    for name, d in sol.groupby("salvaguarda", sort=False):
        pairs = (d.groupby(["lambda_1", "lambda_2"])
                 .agg(**{c: (c, "mean") for c in obj + ["max_aaod_interseccional", "recall_desfav", "auroc", "bal_acc"]},
                      taxa_fav_dp=("taxa_favoravel", "std"), colapsada=("colapsada", "any"))
                 .reset_index())
        cand = pairs[~pairs["colapsada"]] if d["descarta"].iloc[0] else pairs
        cand = cand.dropna(subset=obj)
        F = np.column_stack([1 - cand["desempenho"]] + [cand[c] for c in obj[1:]])
        front = cand[pareto_mask(F)]
        Ff = np.column_stack([1 - front["desempenho"]] + [front[c] for c in obj[1:]])
        useful = front[~front["colapsada"]]
        Fu = np.column_stack([1 - useful["desempenho"]] + [useful[c] for c in obj[1:]]) if len(useful) else np.empty((0, 3))
        ref = np.array([0.5, 0.5, 0.5])
        out.append({
            "salvaguarda": name,
            "pares_colapsados_%": round(100 * pairs["colapsada"].mean(), 1),
            "fronteira_n": len(front),
            "fronteira_colapsadas": int(front["colapsada"].sum()),
            "HV_total": round(hypervolume_3d(Ff, ref), 4) if len(front) else 0.0,
            "HV_util": round(hypervolume_3d(Fu, ref), 4) if len(useful) else 0.0,
            "melhor_AUROC_util": round(useful["auroc"].max(), 3) if len(useful) else np.nan,
            "menor_AAOD_inter_util": round(useful["max_aaod_interseccional"].min(), 3) if len(useful) else np.nan,
            "recall_desfav_util_media": round(useful["recall_desfav"].mean(), 3) if len(useful) else np.nan,
            "dp_taxa_fav_entre_sementes": round(useful["taxa_fav_dp"].mean(), 3) if len(useful) else np.nan,
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="compas_v2")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--sample", type=int, default=None,
                    help="Amostra estratificada (desfecho x subgrupo) do treino da dobra, para bases grandes.")
    ap.add_argument("--reuse", action="store_true", help="Reaproveita as probabilidades já salvas.")
    ap.add_argument("--out-dir", default=os.path.join("runs", "checks"))
    ap.add_argument("--grid", choices=sorted(GRIDS), default="linear",
                    help="Valores de λ1 e λ2: linear (0 a 8, 49 pares) ou log (0 e 0,001 a 8, 100 pares).")
    ap.add_argument("--jobs", type=int, default=1, help="Redes treinadas em paralelo.")
    ap.add_argument("--threads", type=int, default=4, help="Threads do PyTorch por rede.")
    args = ap.parse_args()

    rx.load_registry("thesis")
    attrs = rx.EXPERIMENT_CONFIG[args.dataset]["attr_combinations"][0]
    prep = rx.prepare_dataset(args.dataset, attrs)
    y_all, g_all = prep["y"].to_numpy(), prep["groups"].to_numpy()
    train_idx, _test_idx = prep["splits"][args.fold]          # o teste não é usado
    if args.sample and args.sample < len(train_idx):
        train_idx, _ = validation_split(train_idx, y_all, g_all, frac=1 - args.sample / len(train_idx))
    fit_idx, val_idx = validation_split(train_idx, y_all, g_all)
    tag = f"{args.dataset}_fold{args.fold}" + (f"_n{args.sample}" if args.sample else "") \
        + ("" if args.grid == "linear" else f"_grid{args.grid}")
    print(f"{args.dataset} {attrs}: ajuste {len(fit_idx)}, validação {len(val_idx)}, "
          f"desfavorável na validação {100 * (y_all[val_idx] == 0).mean():.1f}%")

    os.makedirs(args.out_dir, exist_ok=True)
    ppath = os.path.join(args.out_dir, f"safeguards_{tag}_probas.parquet")
    if args.reuse and os.path.exists(ppath):
        probs = pd.read_parquet(ppath)
    else:
        probs = train_grid(args, prep, attrs, fit_idx, val_idx)
        probs.to_parquet(ppath, index=False)

    y_val = y_all[val_idx]
    attr_vals = {a: prep["X"][a].iloc[val_idx].to_numpy() for a in attrs}
    sol = evaluate(probs, y_val, attr_vals, g_all[val_idx], attrs)
    sol.insert(0, "base", args.dataset)
    sol.to_csv(os.path.join(args.out_dir, f"safeguards_{tag}_solucoes.csv"), index=False)
    summ = summarize(sol, attrs)
    summ.insert(0, "base", args.dataset)
    summ.insert(1, "n_ajuste", len(fit_idx))
    summ.insert(2, "n_validacao", len(val_idx))
    summ.insert(3, "desfavoravel_validacao_%", round(100 * (y_val == 0).mean(), 1))
    summ.insert(4, "grade", args.grid)
    summ.to_csv(os.path.join(args.out_dir, f"safeguards_{tag}_resumo.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
