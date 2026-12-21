"""Resultados processados dos experimentos da tese que o painel exibe.

Os arquivos em data/results_thesis/ saem de scripts/recompute_fairness.py, aplicado sobre o
que scripts/collect_results.py juntou no PCAD (runs/, fora do git). Os resultados da
qualificação continuam em data/results/ e não são tocados.

Para atualizar uma execução: recompute_fairness.py --results-dir runs/<run>/results e copiar
runs/<run>/results/n0/all_results.parquet e all_subgroup_results.parquet para
data/results_thesis/<run>/.
"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "results_thesis")
SIH_DIR = os.path.join(ROOT, "sih2024")

MODEL_LABELS = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "FairMLP": "FairMLP"}
OPT_LABELS = {"accuracy": "Accuracy", "recall": "Recall", "precision": "Precision",
              "roc_auc": "AUROC", "average_precision": "AUPRC"}


def sih_available():
    return os.path.exists(os.path.join(SIH_DIR, "all_results.parquet"))


def load_sih_results():
    agg = pd.read_parquet(os.path.join(SIH_DIR, "all_results.parquet"))
    sub = pd.read_parquet(os.path.join(SIH_DIR, "all_subgroup_results.parquet"))
    for df in (agg, sub):
        df["capitulo_n"] = df["dataset"].str.extract(r"cap(\d+)$")[0].astype(int)
        df["config"] = [config_label(m, o, l) for m, o, l in
                        zip(df["model"], df["opt_metric"], df["lambda_fairness"])]
    return agg, sub


def config_label(model, opt_metric, lam):
    if model == "FairMLP":
        return f"FairMLP · λ={lam:g}"
    return f"{MODEL_LABELS.get(model, model)} · {OPT_LABELS.get(opt_metric, opt_metric)}"


# Bases da etapa 1 além do SIH. run = pasta em data/results_thesis/ (cópia de
# runs/<run>/results/n0, saída de scripts/recompute_fairness.py). fav/unfav = rótulos das classes
# (PT, EN) usados nas métricas; sample = população modelada, como aparece no texto.
THESIS_BASES = {
    "srag_v2": dict(
        run="srag", name=("SRAG hospitalizado 2023–2025", "Hospitalised SARI 2023–2025"),
        fav=("cura", "recovery"), unfav=("óbito", "death"),
        sample=("casos de SRAG hospitalizados de 2023 a 2025 com desfecho cura ou óbito, base inteira (689 mil)",
                "hospitalised SARI cases from 2023 to 2025 ending in recovery or death, full data (689k)")),
    "sinasc_v2_prenatal": dict(
        run="sinasc2022", name=("SINASC 2022 · recorte pré-natal", "SINASC 2022 · prenatal subset"),
        fav=("normal", "normal"), unfav=("baixo peso", "low birth weight"),
        sample=("nascidos vivos de 2022, base inteira (2,47 milhões), só com variáveis conhecidas no início do pré-natal",
                "2022 live births, full data (2.47M), only variables known at the start of prenatal care")),
    "sinasc_v2_nascimento": dict(
        run="sinasc2022", name=("SINASC 2022 · recorte nascimento", "SINASC 2022 · birth subset"),
        fav=("normal", "normal"), unfav=("baixo peso", "low birth weight"),
        sample=("nascidos vivos de 2022, base inteira (2,47 milhões), com as variáveis do parto (inclui idade gestacional)",
                "2022 live births, full data (2.47M), with delivery variables (includes gestational age)")),
    "compas_v2": dict(
        run="bases_gerais", name=("COMPAS (v2, com descrição da acusação)", "COMPAS (v2, with charge description)"),
        fav=("não reincidência", "no recidivism"), unfav=("reincidência", "recidivism"),
        sample=("réus do condado de Broward com os filtros da ProPublica (6.688)",
                "Broward County defendants with ProPublica's filters (6,688)")),
    "adult": dict(
        run="bases_gerais", name=("Adult", "Adult"),
        fav=("renda > 50 mil", "income > 50K"), unfav=("renda ≤ 50 mil", "income ≤ 50K"),
        sample=("censo dos EUA de 1994, base inteira", "1994 US census, full data")),
    "acsincome": dict(
        run="bases_gerais", name=("ACSIncome (Folktables)", "ACSIncome (Folktables)"),
        fav=("renda > 50 mil", "income > 50K"), unfav=("renda ≤ 50 mil", "income ≤ 50K"),
        sample=("American Community Survey, base inteira", "American Community Survey, full data")),
    "acspubliccoverage": dict(
        run="bases_gerais", name=("ACSPublicCoverage (Folktables)", "ACSPublicCoverage (Folktables)"),
        fav=("com cobertura", "covered"), unfav=("sem cobertura", "not covered"),
        sample=("American Community Survey, base inteira", "American Community Survey, full data")),
    "intersectional_bias": dict(
        run="bases_gerais", name=("Intersectional Bias (sintética)", "Intersectional Bias (synthetic)"),
        fav=("saudável", "healthy"), unfav=("diagnóstico", "diagnosis"),
        sample=("benchmark sintético (10 mil)", "synthetic benchmark (10k)")),
}
# Metadados do SIH no mesmo formato, para a seção de modelos da aba Dados.
SIH_META = dict(fav=("alta", "discharge"), unfav=("óbito", "death"),
                sample=("amostra de modelagem do capítulo (até 200 mil internações)",
                        "the chapter's modelling sample (up to 200k admissions)"))


def thesis_bases_available():
    return [k for k, m in THESIS_BASES.items()
            if os.path.exists(os.path.join(ROOT, m["run"], "all_results.parquet"))]


def base_meta(key):
    if key is not None and key.startswith("sih_v2_2024_"):
        return SIH_META
    return THESIS_BASES.get(key)


_RUN_CACHE = {}


def _load_run(run):
    if run not in _RUN_CACHE:
        d = os.path.join(ROOT, run)
        agg = pd.read_parquet(os.path.join(d, "all_results.parquet"))
        sub = pd.read_parquet(os.path.join(d, "all_subgroup_results.parquet"))
        for df in (agg, sub):
            df["config"] = [config_label(m, o, l) for m, o, l in
                            zip(df["model"], df["opt_metric"], df["lambda_fairness"])]
        _RUN_CACHE[run] = (agg, sub)
    return _RUN_CACHE[run]


def results_key(dataset_name, year=None, group=None):
    """Chave dos resultados processados para a base selecionada na aba Dados, ou None se ela
    ainda não tiver resultados. Novas bases entram aqui conforme forem processadas."""
    if dataset_name.startswith("SIH") and str(year) == "2024" and group is not None and sih_available():
        return f"sih_v2_2024_cap{int(group):02d}"
    # SRAG: os modelos foram treinados com 2023 a 2025 juntos; a seção aparece em qualquer ano
    # escolhido e o texto dela informa a base de treino.
    if dataset_name.startswith("SRAG") and os.path.exists(os.path.join(ROOT, "srag", "all_results.parquet")):
        return "srag_v2"
    return None


def load_dataset_results(key):
    """Linhas por semente (uma por configuração x semente) e subgrupos da base `key`."""
    if key is None:
        return None, None
    if key.startswith("sih_v2_2024_"):
        agg, sub = load_sih_results()
        a, s = agg[agg["dataset"] == key], sub[sub["dataset"] == key]
        return (a, s) if len(a) else (None, None)
    if key in THESIS_BASES:
        agg, sub = _load_run(THESIS_BASES[key]["run"])
        a, s = agg[agg["dataset"] == key], sub[sub["dataset"] == key]
        return (a, s) if len(a) else (None, None)
    return None, None


def sih_model_subgroup_n(sub, capitulo_n):
    """N de cada subgrupo (raça/cor & sexo) na amostra de modelagem do capítulo.
    Vazio se o capítulo não tiver resultados."""
    d = sub[sub["capitulo_n"] == capitulo_n]
    return (d.groupby("subgroup")[["n_capitulo"]].first()
            .reset_index().rename(columns={"n_capitulo": "n_modelo"}))
