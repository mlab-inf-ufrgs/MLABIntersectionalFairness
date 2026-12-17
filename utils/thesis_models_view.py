"""Etapa 1 da tese nas demais bases (SRAG, SINASC, COMPAS, Adult, ACS, sintética) na página de
Modelos. O SIH tem visão própria (utils/sih_models_view.py), por causa dos 17 capítulos.

Visão geral: uma linha por base e modelo, com média ± desvio entre configurações e sementes.
Por base: a mesma seção de modelos da aba Dados (utils/models_section.py).
"""
import pandas as pd
import streamlit as st

from utils.models_section import render_models_section
from utils.thesis_results import THESIS_BASES, load_dataset_results, thesis_bases_available

MODEL_ORDER = ["RandomForest", "XGBoost", "FairMLP"]
MODEL_NAMES = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "FairMLP": "FairMLP"}


def _L(pt, en):
    return pt if st.session_state.get("lang", "PT") == "PT" else en


def _name(key):
    return _L(*THESIS_BASES[key]["name"])


@st.cache_data(show_spinner=False)
def _overview(keys, lang):
    rows = []
    for k in keys:
        agg, _ = load_dataset_results(k)
        meta = THESIS_BASES[k]
        for m in MODEL_ORDER:
            d = agg[agg["model"] == m]
            if d.empty:
                continue
            fmt = lambda c: f"{d[c].mean():.3f} ± {d[c].std():.3f}" if d[c].notna().any() else "—"
            unfav = meta["unfav"][0] if lang == "PT" else meta["unfav"][1]
            rows.append({
                "base": meta["name"][0] if lang == "PT" else meta["name"][1],
                "modelo": MODEL_NAMES[m],
                "auroc": fmt("roc_auc_mean"),
                "recall_desfav": f"{fmt('recall_desfav_mean')} ({unfav})",
                "max_aaod": fmt("max_aaod_mean"),
            })
    return pd.DataFrame(rows)


def render_thesis_view():
    keys = thesis_bases_available()
    if not keys:
        st.info(_L("Ainda não há resultados da etapa 1 para estas bases.",
                   "There are no stage 1 results for these datasets yet."))
        return

    st.subheader(_L("Etapa 1: modelos de referência nas demais bases",
                    "Stage 1: baseline models on the other datasets"))
    st.markdown(_L(
        "Mesmo protocolo em todas as bases: Random Forest e XGBoost (5 métricas de otimização) e "
        "FairMLP com penalização de justiça λ fixa (0; 0,5; 1; 2; 4), em validação cruzada aninhada "
        "(3 × 3) repetida com 5 sementes. Equidade medida na interseção dos dois atributos protegidos "
        "principais de cada base.",
        "Same protocol for every dataset: Random Forest and XGBoost (5 optimisation metrics) and "
        "FairMLP with a fixed fairness penalty λ (0, 0.5, 1, 2, 4), in nested cross-validation (3 × 3) "
        "repeated with 5 seeds. Fairness measured on the intersection of each dataset's two main "
        "protected attributes."))

    tab_over, tab_base = st.tabs([_L("Visão geral", "Overview"), _L("Por base", "By dataset")])

    with tab_over:
        ov = _overview(tuple(keys), st.session_state.get("lang", "PT"))
        st.dataframe(ov.rename(columns={
            "base": _L("Base", "Dataset"), "modelo": _L("Modelo", "Model"), "auroc": "AUROC",
            "recall_desfav": _L("Recall da classe desfavorável", "Unfavourable-class recall"),
            "max_aaod": _L("Max AAOD (↓)", "Max AAOD (↓)")}),
            hide_index=True, width="stretch")
        st.caption(_L(
            "Média ± desvio padrão entre todas as configurações do modelo (métricas de otimização ou "
            "valores de λ) e as 5 sementes. A classe desfavorável é a rara nas bases do SUS (óbito, "
            "desfecho adverso do nascimento). Com limiar 0,5, os modelos dessas bases predizem a classe "
            "favorável para quase todos: o recall da classe desfavorável fica baixo, e um Max AAOD baixo "
            "pode refletir predição quase uniforme, não um modelo mais justo. Leia as duas colunas juntas.",
            "Mean ± SD across all of the model's configurations (optimisation metrics or λ values) and "
            "the 5 seeds. The unfavourable class is the rare one in the SUS datasets (death, adverse birth "
            "outcome). With a 0.5 threshold, models on these datasets predict the favourable class for "
            "almost everyone: unfavourable-class recall is low, and a low Max AAOD may reflect "
            "near-uniform prediction rather than a fairer model. Read both columns together."))

    with tab_base:
        key = st.selectbox(_L("Base", "Dataset"), keys, format_func=_name, key="thesis_base")
        if key.startswith("sinasc_v2_"):
            st.caption(_L(
                "O SINASC tem dois recortes de variáveis de entrada sobre o mesmo arquivo. Pré-natal: só "
                "o que se conhece no início do pré-natal. Nascimento: acrescenta as variáveis do parto, "
                "entre elas a idade gestacional, que é conhecida junto com o peso e explica a maior parte "
                "do desempenho mais alto.",
                "SINASC has two input-variable subsets on the same file. Prenatal: only what is known at "
                "the start of prenatal care. Birth: adds delivery variables, including gestational age, "
                "which is known together with birth weight and explains most of the higher performance."))
        render_models_section(key, header=False)
