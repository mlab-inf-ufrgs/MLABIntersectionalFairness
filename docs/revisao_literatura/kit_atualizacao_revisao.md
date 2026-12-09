# Kit de atualização da revisão de literatura (Cap. 3)

Versão 2 — 05/12/2026 (janela jan–mar/2027; corpus até 31/12/2026). Documento de trabalho da autora; revisar com a orientadora antes de executar.

**Legenda de origem.** [Doc] = vem da proposta qualificada, da arguição ou de `docs/notion/apontamentos_banca_tese.md`. [Sug] = sugestão de apoio (Claude), sujeita à validação da autora.
**Legenda de referências.** [bib] = já está no `.bib` da proposta. [verificar] = não está no `.bib`; confirmar existência, ano e venue no Scopus/Google Scholar **antes** de citar.

Itens A e B (perguntas de pesquisa e estrutura do capítulo) foram aprovados na conversa e estão resumidos na Seção 0.

---

## 0. Referência rápida: PQs e estrutura aprovadas

| PQ | Pergunta (resumo) | Hipótese |
|---|---|---|
| PQ1 | Quanto o viés interseccional excede o marginal e como se propaga, inclusive sob desbalanceamento extremo? | H1: viés oculto > 0 em todas as bases; H1b: com 90/10, métricas sobre predições binárias mascaram disparidades |
| PQ2 | Mitigação por atributo basta, ou é preciso pressão conjunta sobre a interseção? | H2: cabeças marginais deixam resíduo; cabeça/auditor conjunto o reduz com custo pequeno |
| PQ3 | A busca multiobjetivo (validação separada, múltiplas seeds) domina λ escalar e baselines do estado da arte? | H3: sim na equidade interseccional, com custo computacional reportado |
| PQ4 | As soluções reduzem a dependência de atributos sensíveis/proxies, e a fronteira pode ser reduzida a 1–3 opções? | H4: SHAP distingue mitigação real de superficial; critério a posteriori reduz a fronteira |

Estrutura do Cap. 3: 3.1 Escopo e método · 3.2 Saúde e SUS · 3.3 Justiça interseccional · 3.4 Debiasing adversarial · 3.5 MOO para justiça · 3.6 Baselines pré/pós · 3.7 Desbalanceamento e justiça · 3.8 Interpretabilidade e apoio à decisão · 3.9 Síntese lacunas → PQs.

Ajustes que **não** são revisão, mas usam as referências dela: suavizar teoremas da impossibilidade (2.3.4); fronteira de Pareto contextual (2.4/5.1); origem da CDDL (2.3.2.1); viés de mensuração × desigualdade real no desfecho (2.3.1). [Doc]

---

## C. Protocolo de busca

### C.1 Tipo de revisão [Sug]

**Revisão narrativa estruturada com busca reprodutível**, em dois níveis:

| Nível | Eixos | Método | Por quê |
|---|---|---|---|
| Núcleo | 1 (interseccional), 2 (adversarial), 3 (MOO) | Busca por string em bases + triagem com critérios explícitos + 1 rodada de snowballing | São os eixos em que a tese reivindica originalidade; a banca cobrará cobertura e comparação com o estado da arte |
| Apoio | 4, 5, 6, 7, 8 | Busca dirigida a partir de artigos-semente + snowballing (backward/forward) | Os métodos são canônicos e poucos; busca sistemática custaria tempo sem ganho |

Não seguir PRISMA completo. Para transparência, registrar contagens por etapa (identificados → duplicados → triados → lidos → incluídos) e descrever as buscas conforme o checklist **PRISMA-S** (extensão de relato de buscas; Rethlefsen et al., 2021 [verificar]). Snowballing segundo Wohlin (2014) [verificar]. Opcional e barato: registrar o protocolo no OSF antes de rodar as buscas.

### C.2 Bases [Sug]

| Base | Eixos | Observação |
|---|---|---|
| Scopus | 1–3, 7, 8 | Base principal; cobre a maior parte de IEEE, Springer, Elsevier e boa parte da ACM |
| ACM DL | 1–3 | FAccT, AIES, KDD, GECCO (este é central para MOO) |
| arXiv | 1–3 | Obrigatório em ML; NeurIPS/ICML/ICLR aparecem antes aqui |
| PubMed | 8 (e 7 em saúde) | Literatura clínica e de epidemiologia |
| SciELO / LILACS | 8 | Trabalhos brasileiros com dados do DATASUS |

Web of Science e IEEE Xplore: **dispensados** pela sobreposição com o Scopus. Frase para o texto: "Web of Science e IEEE Xplore não foram consultados separadamente por apresentarem alta sobreposição com o Scopus para as venues da área."

Proceedings de NeurIPS/ICML/ICLR nem sempre estão indexados no Scopus: a combinação arXiv + snowballing cobre essa lacuna. Para conferir se um preprint foi publicado, usar DBLP ou Semantic Scholar.

### C.3 Recorte temporal [Sug]

- Núcleo: **01/01/2023 a 31/12/2026** (sobrepõe a busca Asta 2020–2025 para recuperar o que ela perdeu).
- Eixos de apoio: sem limite inferior para os artigos-semente canônicos; buscas complementares de 2020 em diante.
- Após a busca: alertas do Google Scholar até a defesa (C.7).

### C.4 Strings de busca [Sug]

Sintaxe do Scopus. Rodar primeiro uma **calibração** (S1 do cronograma): se um eixo passar de ~300 resultados, apertar o bloco de método; se tiver menos de ~30, afrouxar. Registrar cada versão na aba `Log_buscas` da planilha.

Bloco comum de escopo (B0), aplicado a todos os eixos do núcleo:

```
AND PUBYEAR > 2022 AND PUBYEAR < 2027
AND ( LIMIT-TO ( LANGUAGE , "English" ) OR LIMIT-TO ( LANGUAGE , "Portuguese" ) OR LIMIT-TO ( LANGUAGE , "Spanish" ) )
AND ( LIMIT-TO ( DOCTYPE , "ar" ) OR LIMIT-TO ( DOCTYPE , "cp" ) )
```

**Eixo 1 — justiça interseccional (métricas, resíduo marginal, grupo de referência)**

```
TITLE-ABS-KEY (
  ( intersectional* OR "subgroup fairness" OR "multiple sensitive attributes"
    OR "multiple protected attributes" OR "fairness gerrymandering"
    OR "multi-attribute fairness" OR "differential fairness" OR multicalibrat* )
  AND ( fair* OR bias OR discriminat* OR equit* )
  AND ( "machine learning" OR classif* OR predict* )
)
AND NOT TITLE-ABS-KEY ( "large language model" OR LLM OR "text-to-image" OR "face recognition" )
```

**Eixo 2 — debiasing adversarial**

```
TITLE-ABS-KEY (
  ( "adversarial debiasing" OR "adversarial learning" OR "adversarial training"
    OR "gradient reversal" OR "domain adversarial" OR "adversarial representation" )
  AND ( fair* OR bias OR "sensitive attribute" OR "protected attribute" OR demographic* )
  AND ( classif* OR predict* OR tabular )
)
AND NOT TITLE-ABS-KEY ( "adversarial attack" OR "adversarial example" OR "adversarial robustness" OR "large language model" )
```

**Eixo 3 — otimização multiobjetivo para justiça**

```
TITLE-ABS-KEY (
  ( "multi-objective" OR multiobjective OR "many-objective" OR "pareto front"
    OR "pareto optimal" OR NSGA* OR "evolutionary algorithm" OR "hypervolume"
    OR "multi-objective bayesian optimization" OR "hyperparameter optimization" )
  AND ( fair* OR bias OR discriminat* OR equit* )
  AND ( "machine learning" OR classif* OR "neural network" )
)
```

**Adaptações.**
- ACM DL: busca avançada, campos Title + Abstract, mesmos blocos, filtro 2023–2026.
- arXiv: categorias `cs.LG`, `cs.CY`, `stat.ML`, `cs.NE`; usar a busca avançada com os termos centrais de cada eixo (ex.: `abs:"intersectional" AND abs:fairness`). Incluir preprint apenas se 2025–2026 **ou** com versão publicada localizada.
- PubMed (eixo 8):
  ```
  ("machine learning"[tiab] OR "artificial intelligence"[tiab] OR "prediction model"[tiab])
  AND (fairness[tiab] OR bias[tiab] OR equity[tiab] OR disparit*[tiab])
  AND (Brazil[tiab] OR DATASUS[tiab] OR SINASC[tiab] OR SIH[tiab] OR SIM[tiab] OR SINAN[tiab] OR "Unified Health System"[tiab])
  ```
- SciELO/LILACS (eixo 8): `(aprendizado de máquina OR inteligência artificial) AND (viés OR equidade OR desigualdade) AND (DATASUS OR SINASC OR SIH OR SIM OR SINAN)`.

**Eixos de apoio: buscas dirigidas.** Partir dos artigos-semente da Seção D e fazer uma rodada de snowballing (citações e citantes) no Semantic Scholar ou Connected Papers. Para os eixos 7 e 6, rodar no Scopus uma string curta de reforço:
- Eixo 7: `TITLE-ABS-KEY ( ( "class imbalance" OR imbalanced OR oversampling OR undersampling OR SMOTE OR reweigh* ) AND fair* AND classif* ) AND PUBYEAR > 2019 AND PUBYEAR < 2027`
- Eixo 6: `TITLE-ABS-KEY ( ( "pareto front" OR "multi-objective" ) AND ( "knee point" OR "decision making" OR "solution selection" OR TOPSIS OR "a posteriori" ) AND fair* )`

### C.5 Critérios de inclusão e exclusão [Sug, derivado do escopo pedido pela banca]

| Código | Inclusão (núcleo) |
|---|---|
| I1 | Publicado entre 01/01/2023 e 31/12/2026 (online first conta pela data online), revisado por pares (ou preprint 2025–2026, ou com versão publicada) |
| I2 | Dados **tabulares** ou método explicitamente aplicável a dados tabulares |
| I3 | Tarefa de **classificação** (binária, ou multiclasse redutível a binária) |
| I4 | Propõe ou avalia empiricamente uma métrica ou estratégia de mitigação que considera **mais de um atributo sensível** ou subgrupos interseccionais (eixo 1), mitigação **adversarial** (eixo 2) ou **otimização multiobjetivo** desempenho × justiça (eixo 3) |
| I5 | Inglês, português ou espanhol; texto completo acessível |

| Código | Exclusão |
|---|---|
| E1 | Somente imagem, texto, áudio, grafos ou LLMs, sem avaliação em dados tabulares |
| E2 | Ranking, recomendação, regressão ou clustering |
| E3 | Sem avaliação empírica nem formal (opinião, editorial, resumo) |
| E4 | "Adversarial" no sentido de robustez ou ataques |
| E5 | Revisões e surveys (não entram na síntese; viram **sementes** de snowballing) |
| E6 | Duplicado ou versão anterior de trabalho incluído (manter a versão publicada mais completa) |

Eixo 8 relaxa I2–I4: inclui qualquer trabalho de AM com dados do DATASUS que meça viés, equidade ou desigualdade por subgrupo, e estudos epidemiológicos brasileiros que deem magnitudes de referência (ex.: desigualdade racial em desfecho perinatal). [Doc: revisor ERAMIA]

### C.6 Fluxo de triagem [Sug]

1. Exportar os resultados em RIS/BibTeX → Zotero (ou Rayyan, se preferir triagem em tela). Remover duplicados.
2. **Triagem por título e resumo:** uma passagem, decisão incluir / excluir (com código) / talvez. Meta: ~1 min por registro.
3. **Leitura dirigida** dos incluídos e "talvez": ler resumo, método, tabela de resultados e limitações. Não ler do início ao fim. Meta: ~15 min por artigo, preenchendo a planilha durante a leitura.
4. **Snowballing:** 1 rodada, apenas a partir dos incluídos mais relevantes ao eixo (no máximo 5 por eixo).
5. **Regra de parada:** parar a extração de um eixo quando ~5 artigos seguidos não acrescentarem nada novo às colunas de método e de lacuna (saturação). Registrar a regra no texto.
6. **Teto de esforço:** ~40–60 artigos extraídos no total (núcleo ~30–40; apoio ~15–20). Se passar disso, priorizar por relevância às PQs, não por completude.
7. Rigor com uma revisora só: triar novamente uma amostra de 10% dos excluídos ao fim e registrar a concordância consigo mesma; discutir os casos "talvez" com a orientadora.

### C.7 Acompanhamento contínuo [Doc: Lilian; Sug: termos]

Criar alertas no Google Scholar (e, se quiser, alertas de busca salvos no Scopus):
- `"intersectional fairness"`
- `"adversarial debiasing" fairness`
- `fairness "multi-objective" OR "pareto front"`
- `fairness "class imbalance"`
- `fairness "machine learning" Brazil OR DATASUS`

Reservar ~30 min por mês para triar os alertas, usando a mesma planilha (coluna `Origem` = alerta).

---

## D. Artigos-semente e leituras-âncora por eixo

O objetivo é dar ponto de partida e alvos de snowballing, não substituir a busca. Tudo marcado [verificar] precisa ser confirmado antes de entrar no `.bib`. Não incluí itens sobre os quais não tenho segurança razoável de que existam.

| Eixo | Referência | Status | Papel na tese |
|---|---|---|---|
| 1 | Kearns et al. (2018), fairness gerrymandering | [bib] | Definição e auditor de subgrupos |
| 1 | Hébert-Johnson et al. (2018), multicalibration, ICML | [verificar] | Noção de justiça para coleções de subgrupos |
| 1 | Foulds et al. (2020), "An intersectional definition of fairness" (differential fairness), ICDE | [verificar] | Métrica interseccional com suavização para subgrupos pequenos |
| 1 | Wang, Ramaswamy & Russakovsky (2022) | [bib] | Recomendações para interseccionalidade; avaliação além de pares |
| 1 | Gohar & Cheng (2023), survey | [bib] | Semente de snowballing |
| 1 | Chouldechova (2017), impossibilidade em risk scores, Big Data | [verificar] | Para suavizar 2.3.4, com Kleinberg et al. [bib] |
| 1 | Rodolfa et al. (2021), trade-offs desprezíveis entre justiça e acurácia, Nature Machine Intelligence | [verificar] | Mostra que melhorar as duas coisas é possível (pedido do Joel) |
| 1 | Wachter, Mittelstadt & Russell (2021), "Why fairness cannot be automated", Computer Law & Security Review | [verificar] | Origem da CDDL [Doc: revisor ERAMIA] |
| 2 | Ganin et al. (2016), domain-adversarial training (GRL), JMLR | [verificar] | Fonte do GRL e do agendamento de λ, que ajuda a justificar λmax |
| 2 | Zhang, Lemoine & Mitchell (2018) | [bib] | Debiasing adversarial original |
| 2 | Madras et al. (2018), LAFTR, ICML | [verificar] | Representações justas adversariais; justificativa teórica |
| 2 | Elazar & Goldberg (2018), remoção adversarial de atributos demográficos, EMNLP | [verificar] | Evidência de vazamento residual: o adversário "perde", mas o atributo continua recuperável. Base para os casos degenerados (Joel) |
| 3 | Deb et al. (2002) NSGA-II; Deb & Jain (2014) NSGA-III | [bib] | Algoritmos |
| 3 | Geden & Andrews (2021); Martinez et al. (2020) | [bib] | MOO para justiça já na revisão |
| 3 | Literatura de otimização de hiperparâmetros multiobjetivo com justiça (ex.: trabalhos que usam a fronteira de Pareto para ajuste justo) | [verificar: localizar via busca do eixo 3] | Comparadores mais próximos da proposta |
| 3 | Otimização bayesiana multiobjetivo (ParEGO; qEHVI/qNEHVI) | [verificar] | Alternativa adaptativa e mais barata que algoritmos evolutivos (Joel); objetivo de custo |
| 4 | Kamiran & Calders (2012), reweighing, KAIS | [verificar] | Baseline pré-processamento |
| 4 | Agarwal et al. (2018), "A reductions approach to fair classification", ICML (Exponentiated Gradient) | [verificar] | Baseline em-processamento |
| 4 | Hardt, Price & Srebro (2016) | [bib] | Base do ThresholdOptimizer |
| 4 | Bird et al. (2020), Fairlearn, relatório técnico Microsoft | [verificar] | Citar a ferramenta usada |
| 4 | Bellamy et al. (2019), AIF360 | [bib] | Ferramenta e implementação de referência |
| 5 | Lundberg & Lee (2017) | [bib] | SHAP |
| 5 | Begley et al. (2020), explicabilidade para justiça (Shapley sobre métricas de justiça), arXiv | [verificar: incerto] | Explicar a disparidade, não só a predição. Responde à crítica do SHAP sem atributos protegidos |
| 5 | Slack et al. (2020), "Fooling LIME and SHAP", AIES | [verificar] | Limites do SHAP como auditoria; risco de ajuste superficial |
| 6 | Literatura de seleção de ponto na fronteira (knee point; TOPSIS; tomada de decisão multicritério a posteriori) | [verificar: localizar pela string de reforço do eixo 6] | Reduzir a fronteira a 1–3 opções para o profissional |
| 7 | He & Garcia (2009) | [bib] | Desbalanceamento clássico |
| 7 | Literatura de "fair oversampling" e "fair SMOTE" | [verificar: localizar pela string do eixo 7] | Decisão sobre o 90/10 do SINASC |
| 7 | Amir et al. (2021), seeds | [bib] | Estocasticidade |
| 8 | Obermeyer et al. (2019) | [bib] | Viés de mensuração no rótulo |
| 8 | Barros et al. (2025b; 2026 ERAMIA) | [bib] | Revisão anterior e auditoria do SINASC |
| 8 | Epidemiologia perinatal brasileira sobre desigualdade racial (ex.: Leal et al., Nascer no Brasil) | [verificar] | Magnitudes de referência para comparar resultados [Doc: revisor ERAMIA] |

Itens das anotações da banca que a busca deve cobrir, mas que não ganharam seção própria: **justiça individual** (consistência por vizinhança) [Doc: Mariana], que entra em 3.3.1; e o **V de Cramér para proxies**, que é método estatístico clássico e basta citar um manual.

---

## E. Planilha de extração

Arquivo: `docs/revisao_literatura/extracao_revisao.xlsx`. Abas:

| Aba | Conteúdo |
|---|---|
| `Leia-me` | Legenda dos campos e códigos |
| `Extracao` | Uma linha por artigo incluído (campos abaixo) |
| `Triagem` | Todos os registros triados: decisão + código de exclusão |
| `Log_buscas` | Data, base, eixo, versão da string, nº de resultados (para o relato PRISMA-S) |
| `Sementes` | A tabela da Seção D, com coluna de verificação |
| `Cronograma` | A tabela da Seção F, com coluna de status |

Campos de `Extracao` (agrupados; listas suspensas onde há valores fixos):
- **Identificação:** ID, chave do .bib, autores, ano, venue, tipo (periódico / conferência / preprint), DOI, origem (busca / snowballing / alerta), eixo(s), PQ(s).
- **Contexto:** domínio, usa dados de saúde? usa DATASUS/SUS?, datasets, tipo de dado, tarefa.
- **Justiça:** atributos sensíveis, nº de atributos, tratamento interseccional (unidimensional / marginal multiatributo / achatado / estrutural), definição do grupo de referência, métricas de justiça, justiça de grupo ou individual.
- **Método:** etapa (pré / em / pós), método de mitigação, adversário (por atributo / conjunto / nenhum), tipo de otimização (escalar / MOO evolutivo / MOO bayesiano / bilevel / outro), algoritmo MOO, como escolhe a solução final.
- **Protocolo:** métricas de desempenho, baselines comparados, validação separada? (S/N), múltiplas seeds ou variabilidade? (S/N), trata subgrupos pequenos ou incerteza? (como), trata desbalanceamento? (como), custo computacional reportado? (S/N), interpretabilidade (qual), código disponível? (S/N).
- **Síntese:** achado principal (1 frase), limitação (1 frase), **uso na tese** (seção do Cap. 3 + escolha metodológica que respalda), candidato a baseline? (S/N), nota de 1 a 3 de relevância.

Os campos de protocolo são os que mais rendem para o texto: eles mostram, com contagens, quantos trabalhos usam validação separada, seeds e intervalos de confiança. Isso respalda as suas escolhas metodológicas.

---

## F. Cronograma

Premissa [Sug]: revisão entre **04/01 e 31/03/2027**, com cerca de 3,5–4 h por semana (~44 h no total) e a semana de Carnaval (08–12/02) como folga. O corpus vai até **31/12/2026**. O detalhamento por tarefa está em `notion_cronograma_revisao.csv`, e as issues iniciais em `linear_issues_iniciais.md`. Os IDs são os mesmos nos dois arquivos.

| Semana | Período | Atividade | Saída verificável |
|---|---|---|---|
| S1 | 04–08/01 | Validar o kit com a orientadora; configurar Zotero e alertas; verificar as sementes [verificar] | Aba `Sementes` sem pendências |
| S2 | 11–15/01 | Calibrar as strings E1–E3 no Scopus; adaptar para ACM e arXiv | `Log_buscas` com as strings finais |
| S3 | 18–22/01 | Rodar as buscas do núcleo; exportar; deduplicar | Contagens do fluxograma |
| S4 | 25–29/01 | Triagem por título e resumo dos eixos 1–3 | `Triagem` completa |
| S5 | 01–05/02 | Reforço dos eixos 6 e 7; extração do eixo 4 | Lista de baselines fechada |
| — | 08–12/02 | Carnaval / folga | — |
| S6 | 15–19/02 | Extração dos eixos 2, 3 e 6 | ~20 linhas em `Extracao` |
| S7 | 22–26/02 | Extração dos eixos 1 e 7 | ~35 linhas |
| S8 | 01–05/03 | Snowballing; busca de fechamento só para 2026; eixo 5 | Novos registros triados |
| S9 | 08–12/03 | Eixo 8 (PubMed, SciELO/LILACS); retriagem de 10%; congelar o corpus | Corpus final; fluxograma fechado |
| S10 | 15–19/03 | Redigir 3.3–3.5 | Rascunho |
| S11 | 22–26/03 | Redigir 3.1, 3.2, 3.6–3.9 | Rascunho completo |
| S12 | 29–31/03 | Ajustes no Cap. 2; enviar à orientadora | Cap. 3 enviado |

**Busca de fechamento (S8):** as bases indexam com atraso, então uma busca feita em janeiro ainda não traz tudo o que saiu em dez/2026. Em março, as mesmas strings são rodadas de novo com `PUBYEAR = 2026`, e só os registros novos são triados. Registrar as duas datas de busca no texto (3.1).

**Dependência com os experimentos:** a lista de baselines (S4) e as decisões sobre desbalanceamento (eixo 7) e seleção na fronteira (eixo 6) alimentam o protocolo experimental. Como os experimentos no PCAD já estão rodando, o cronograma antecipa os eixos 4, 6 e 7 (S5–S7).

**Se o tempo apertar** (ordem de corte): reduzir o eixo 8 a busca dirigida → fazer snowballing só no eixo 1 → baixar o teto para ~35 artigos. Não cortar: eixos 2 e 3 e a lista de baselines, porque a banca cobrou explicitamente.
