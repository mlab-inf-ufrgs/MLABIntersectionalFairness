"""Etapa 2 (preparação do NSGA): comparação de salvaguardas contra soluções triviais, por base.

Lê data/results_thesis/salvaguardas/*_resumo.csv e *_solucoes.csv, gerados por
scripts/compare_safeguards.py (no PCAD: pcad/safeguards_array.slurm). Tudo medido na validação.
"""
import glob
import os
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from utils.pareto import pareto_mask
from utils.thesis_results import THESIS_BASES

DIR = os.path.join(os.path.dirname(__file__), "..", "data", "results_thesis", "salvaguardas")
ORDER = ["nenhuma", "limiar", "descarte", "metrica", "pesos", "limiar+descarte"]
NAMES = {
    "nenhuma": ("Nenhuma", "None"),
    "limiar": ("Limiar na validação", "Validation threshold"),
    "descarte": ("Descarte", "Discard"),
    "metrica": ("Métrica (acur. balanceada)", "Metric (balanced acc.)"),
    "pesos": ("Pesos de classe", "Class weights"),
    "limiar+descarte": ("Limiar + descarte", "Threshold + discard"),
}
USEFUL_COLOR, COLLAPSED_COLOR = "#2a78d6", "#a8a7a0"     # slot 1 da paleta; cinza neutro


def _pt():
    return st.session_state.get("lang", "PT") == "PT"


def _L(pt, en):
    return pt if _pt() else en


def _sg(k):
    return NAMES[k][0] if _pt() else NAMES[k][1]


def available():
    return bool(glob.glob(os.path.join(DIR, "*_resumo.csv")))


def _base_name(key):
    if key in THESIS_BASES:
        return THESIS_BASES[key]["name"][0 if _pt() else 1]
    m = re.match(r"sih_v2_(\d{4})_cap(\d+)$", key)
    if m:
        return f"SIH {m.group(1)} · " + _L("cap. ", "ch. ") + str(int(m.group(2)))
    return key


@st.cache_data(show_spinner=False)
def _load():
    res = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(DIR, "*_resumo.csv")))],
                    ignore_index=True)
    sol = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(DIR, "*_solucoes.csv")))],
                    ignore_index=True)
    res["fronteira_colapsadas_%"] = 100 * res["fronteira_colapsadas"] / res["fronteira_n"].where(res["fronteira_n"] > 0)
    return res, sol


METRICS = {  # coluna: (rótulo PT, rótulo EN, menor é melhor)
    "fronteira_colapsadas_%": ("% da fronteira colapsada", "% of front collapsed", True),
    "pares_colapsados_%": ("% dos pares (λ1, λ2) que colapsam", "% of (λ1, λ2) pairs that collapse", True),
    "HV_util": ("Hipervolume útil", "Useful hypervolume", False),
    "menor_AAOD_inter_util": ("Menor Max AAOD interseccional útil", "Lowest useful intersectional Max AAOD", True),
    "recall_desfav_util_media": ("Recall da classe desfavorável (fronteira útil)", "Unfavourable-class recall (useful front)", False),
}


def _m(k):
    return METRICS[k][0] if _pt() else METRICS[k][1]


def render_safeguards_view():
    res, sol = _load()
    st.subheader(_L("Etapa 2: salvaguardas contra soluções triviais",
                    "Stage 2: safeguards against trivial solutions"))
    st.markdown(_L(
        "Na rede adversarial, λ alto pode levar o modelo a predizer o desfecho favorável para todos. "
        "As métricas de equidade vão a zero sem que o modelo seja mais justo, e essas soluções entram "
        "na fronteira de Pareto. Antes de montar o NSGA-II, seis salvaguardas foram comparadas sobre as "
        "mesmas redes: 49 pares (λ1, λ2) × 3 sementes, treinadas no ajuste e avaliadas **só na "
        "validação** (o teste não é usado nesta escolha).",
        "In the adversarial network, a high λ can make the model predict the favourable outcome for "
        "everyone. Fairness metrics drop to zero without the model being fairer, and these solutions "
        "enter the Pareto front. Before building NSGA-II, six safeguards were compared on the same "
        "networks: 49 (λ1, λ2) pairs × 3 seeds, trained on the fitting set and evaluated **on the "
        "validation set only** (the test set is not used for this choice)."))
    with st.expander(_L("O que é cada salvaguarda", "What each safeguard is")):
        st.markdown(_L(
            "- **Nenhuma**: limiar 0,5; desempenho = AUROC.\n"
            "- **Limiar na validação**: limiar que maximiza a acurácia balanceada na validação.\n"
            "- **Descarte**: soluções colapsadas (mais de 99% das predições numa só classe, em alguma "
            "semente) saem da fronteira.\n"
            "- **Métrica**: desempenho medido pela acurácia balanceada, que penaliza predizer uma classe só.\n"
            "- **Pesos de classe**: as duas classes pesam o mesmo na perda da tarefa.\n"
            "- **Limiar + descarte**: as duas combinadas.",
            "- **None**: 0.5 threshold; performance = AUROC.\n"
            "- **Validation threshold**: threshold maximising balanced accuracy on validation.\n"
            "- **Discard**: collapsed solutions (over 99% of predictions in one class, in some seed) are "
            "removed from the front.\n"
            "- **Metric**: performance measured by balanced accuracy, which penalises predicting a single class.\n"
            "- **Class weights**: both classes weigh the same in the task loss.\n"
            "- **Threshold + discard**: both combined."))

    bases = list(dict.fromkeys(res["base"]))
    tab_over, tab_base = st.tabs([_L("Visão geral", "Overview"), _L("Por base", "By dataset")])

    with tab_over:
        metric = st.selectbox(_L("Métrica", "Metric"), list(METRICS), format_func=_m, key="sg_metric")
        lower = METRICS[metric][2]
        hm = res.assign(base_nome=res["base"].map(_base_name), salvaguarda_nome=res["salvaguarda"].map(_sg))
        base_order = [_base_name(b) for b in bases]
        sg_order = [_sg(k) for k in ORDER if k in set(res["salvaguarda"])]
        enc = dict(x=alt.X("salvaguarda_nome:N", sort=sg_order, title=None, axis=alt.Axis(labelAngle=-25, labelLimit=200)),
                   y=alt.Y("base_nome:N", sort=base_order, title=None, axis=alt.Axis(labelLimit=260)))
        rect = alt.Chart(hm).mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color(f"{metric}:Q", title=_m(metric), scale=alt.Scale(scheme="blues", reverse=lower)),
            tooltip=[alt.Tooltip("base_nome:N", title=_L("Base", "Dataset")),
                     alt.Tooltip("salvaguarda_nome:N", title=_L("Salvaguarda", "Safeguard")),
                     alt.Tooltip(f"{metric}:Q", format=".3f", title=_m(metric)),
                     alt.Tooltip("fronteira_n:Q", title=_L("Soluções na fronteira", "Front size")),
                     alt.Tooltip("fronteira_colapsadas:Q", title=_L("Colapsadas na fronteira", "Collapsed on front"))],
            **enc)
        st.altair_chart(rect.properties(height=max(160, 28 * len(bases))), width="stretch")
        st.caption(_L(
            f"Cor mais escura = melhor ({'menor' if lower else 'maior'} valor). \"Útil\" = sem soluções "
            "colapsadas. O hipervolume da salvaguarda Métrica usa outra medida de desempenho e não é "
            "comparável ao das demais.",
            f"Darker = better ({'lower' if lower else 'higher'} value). \"Useful\" = without collapsed "
            "solutions. The Metric safeguard's hypervolume uses a different performance measure and is "
            "not comparable with the others."))

        agg = (res.groupby("salvaguarda")
               .agg(bases_com_colapso_na_fronteira=("fronteira_colapsadas", lambda s: int((s > 0).sum())),
                    pares_colapsados=("pares_colapsados_%", "mean"),
                    hv_util=("HV_util", "mean"),
                    aaod=("menor_AAOD_inter_util", "mean"),
                    recall=("recall_desfav_util_media", "mean"))
               .reindex([k for k in ORDER if k in set(res["salvaguarda"])]).reset_index())
        agg["salvaguarda"] = agg["salvaguarda"].map(_sg)
        st.markdown(_L(f"**Resumo nas {len(bases)} bases**", f"**Summary over the {len(bases)} datasets**"))
        st.dataframe(agg.rename(columns={
            "salvaguarda": _L("Salvaguarda", "Safeguard"),
            "bases_com_colapso_na_fronteira": _L("Bases com colapso na fronteira", "Datasets with collapse on front"),
            "pares_colapsados": _L("% de pares que colapsam (média)", "% of pairs collapsing (mean)"),
            "hv_util": _L("Hipervolume útil (média)", "Useful hypervolume (mean)"),
            "aaod": _L("Menor Max AAOD interseccional útil (média)", "Lowest useful intersectional Max AAOD (mean)"),
            "recall": _L("Recall da classe desfavorável (média)", "Unfavourable-class recall (mean)")})
            .style.format(precision=3), hide_index=True, width="stretch")

    with tab_base:
        base = st.selectbox(_L("Base", "Dataset"), bases, format_func=_base_name, key="sg_base")
        r = res[res["base"] == base].iloc[0]
        st.caption(_L(
            f"Ajuste: {int(r['n_ajuste']):,} casos; validação: {int(r['n_validacao']):,} "
            f"({r['desfavoravel_validacao_%']:.1f}% da classe desfavorável). Dobra 1 de 3, sementes 42 a 44."
            .replace(",", "."),
            f"Fitting: {int(r['n_ajuste']):,} cases; validation: {int(r['n_validacao']):,} "
            f"({r['desfavoravel_validacao_%']:.1f}% unfavourable class). Fold 1 of 3, seeds 42 to 44."))
        _scatter_grid(sol[sol["base"] == base])


def _scatter_grid(d):
    attr_cols = [c for c in d.columns if c.startswith("max_aaod_") and c != "max_aaod_interseccional"
                 and d[c].notna().any()]
    pairs = (d.groupby(["salvaguarda", "lambda_1", "lambda_2"])
             .agg(desempenho=("desempenho", "mean"), auroc=("auroc", "mean"),
                  aaod_inter=("max_aaod_interseccional", "mean"),
                  **{c: (c, "mean") for c in attr_cols},
                  taxa_fav=("taxa_favoravel", "mean"), recall_desfav=("recall_desfav", "mean"),
                  colapsada=("colapsada", "any"), descarta=("descarta", "first"))
             .reset_index())
    rows = []
    for k, g in pairs.groupby("salvaguarda"):
        g = g.copy()
        cand = (~g["colapsada"] if g["descarta"].iloc[0] else pd.Series(True, index=g.index)) \
            & g[["desempenho"] + attr_cols].notna().all(axis=1)
        F = np.column_stack([1 - g.loc[cand, "desempenho"]] + [g.loc[cand, c] for c in attr_cols])
        g["fronteira"] = False
        g.loc[g.index[cand][pareto_mask(F)], "fronteira"] = True
        rows.append(g)
    p = pd.concat(rows, ignore_index=True)
    p["nome"] = p["salvaguarda"].map(_sg)
    p["estado"] = np.where(p["colapsada"], _L("colapsada", "collapsed"), _L("útil", "useful"))
    p["par"] = "λ1=" + p["lambda_1"].map("{:g}".format) + ", λ2=" + p["lambda_2"].map("{:g}".format)
    states = [_L("útil", "useful"), _L("colapsada", "collapsed")]
    tip = [alt.Tooltip("nome:N", title=_L("Salvaguarda", "Safeguard")), alt.Tooltip("par:N", title="λ"),
           alt.Tooltip("desempenho:Q", format=".3f", title=_L("Desempenho", "Performance")),
           alt.Tooltip("aaod_inter:Q", format=".3f", title=_L("Max AAOD interseccional", "Intersectional Max AAOD")),
           alt.Tooltip("taxa_fav:Q", format=".3f", title=_L("Taxa de predição favorável", "Favourable prediction rate")),
           alt.Tooltip("recall_desfav:Q", format=".3f", title=_L("Recall da classe desfavorável", "Unfavourable-class recall")),
           alt.Tooltip("estado:N", title=_L("Estado", "State"))]
    base = alt.Chart(p).encode(
        x=alt.X("aaod_inter:Q", title=_L("Max AAOD interseccional (↓)", "Intersectional Max AAOD (↓)"),
                scale=alt.Scale(zero=True)),
        y=alt.Y("desempenho:Q", title=_L("Desempenho (↑)", "Performance (↑)"), scale=alt.Scale(zero=False)))
    pts = base.mark_point(size=70, filled=True, opacity=0.85, stroke="white", strokeWidth=0.8).encode(
        color=alt.Color("estado:N", scale=alt.Scale(domain=states, range=[USEFUL_COLOR, COLLAPSED_COLOR]),
                        title=_L("Solução", "Solution")),
        shape=alt.Shape("estado:N", scale=alt.Scale(domain=states, range=["circle", "cross"]), title=_L("Solução", "Solution")),
        tooltip=tip)
    ring = base.transform_filter("datum.fronteira").mark_point(size=260, filled=False, color="#52514e",
                                                               strokeWidth=1.4).encode(tooltip=tip)
    chart = (alt.layer(pts, ring, data=p).properties(width=260, height=220)
             .facet(facet=alt.Facet("nome:N", sort=[_sg(k) for k in ORDER], title=None), columns=3)
             .resolve_scale(y="shared"))
    st.altair_chart(chart, width="content")
    st.caption(_L(
        "Cada ponto é um par (λ1, λ2), média das 3 sementes; X cinza = colapsou em ao menos uma semente. "
        "Círculos = fronteira de Pareto da salvaguarda, com três objetivos: desempenho e Max AAOD de cada "
        "atributo (o eixo horizontal mostra o AAOD interseccional, que não é objetivo). Desempenho = AUROC, "
        "exceto na salvaguarda Métrica (acurácia balanceada). Na salvaguarda Limiar, o limiar é escolhido "
        "na mesma validação, o que torna os valores levemente otimistas; o teste final corrige isso.",
        "Each point is a (λ1, λ2) pair, mean of 3 seeds; grey X = collapsed in at least one seed. Rings = "
        "the safeguard's Pareto front, with three objectives: performance and each attribute's Max AAOD "
        "(the horizontal axis shows intersectional AAOD, which is not an objective). Performance = AUROC, "
        "except for the Metric safeguard (balanced accuracy). With the Threshold safeguard, the threshold is "
        "chosen on the same validation set, making values slightly optimistic; the final test corrects this."))
