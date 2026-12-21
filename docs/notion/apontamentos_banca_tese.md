# Apontamentos da banca – Proposta de Tese

Fontes: arguição da banca (Profa. Lilian e Prof. Joel), observações da orientadora (Mariana) e revisão do ERAMIA 2026. Prioridade entre colchetes; status em itálico. Status: Requer validação, Não iniciado, Em andamento, Aguarda avaliação após execução, Concluído.

Atualizado em 15/12/2026. Gerado a partir de apontamentos_banca_tese.csv (fonte única).

## Decisões com a orientadora

- [ ] **[Alta]** Decisão 1 — Escopo: saúde ou genérico — _Banca – Lilian_ · Seção: — · _Requer validação_
    - Opção A: domínios de alto impacto, saúde como caso principal, Adult e COMPAS como benchmarks. Opção B: só bases do SUS (SIH, SRAG, SINASC), Adult e COMPAS em apêndice. Com SIH e SRAG prontos, B ficou viável e responde mais diretamente à banca.
- [ ] **[Alta]** Decisão 2 — Grupo privilegiado — _Banca – Lilian_ · Seção: — · _Requer validação_
    - Manter o grupo de maior taxa de sucesso (com n >= 30), renomear para grupo de referência e justificar no texto. Já é a regra do código para todas as bases.
- [ ] **[Alta]** Decisão 3 — Objetivos do NSGA — _Banca – Joel; Orientadora – Mariana_ · Seção: — · _Requer validação_
    - Começar só com objetivos marginais; objetivo interseccional como próximo passo.
- [ ] **[Alta]** Decisão 4 — Algoritmo de otimização — _Banca – Lilian; Banca – Joel_ · Seção: — · _Requer validação_
    - NSGA-II com três objetivos; NSGA-III só se ultrapassar três.
- [ ] **[Alta]** Decisão 5 — Atributos protegidos e SHAP — _Banca – Lilian; Banca – Joel_ · Seção: — · _Requer validação_
    - Definir antes de implementar: a escolha muda o que o SHAP consegue auditar.
- [ ] **[Alta]** Decisão 6 — Desbalanceamento e soluções triviais nas bases do SUS — _Banca – Lilian; Banca – Joel_ · Seção: — · _Requer validação_
    - Generalizada (antes só SINASC): SIH e SRAG também levam a modelos que preveem o desfecho favorável para quase todos. Opções: pesos de classe, ajuste de limiar na validação, métrica de seleção sensível à classe rara (ex.: PR-AUC ou recall de óbito). Inclui as salvaguardas contra soluções degeneradas na fronteira. [15/12/2026] No SINASC pré-natal o modelo também prevê Normal para quase todos (recall 0,99).
- [ ] **[Alta]** Decisão 7 — Estrutura do documento — _Banca – Lilian; Orientadora – Mariana_ · Seção: — · _Requer validação_
    - Cap. 4 vira estudo diagnóstico (não Experimentos), antes da proposta.
- [ ] **[Alta]** Decisão 8 — Camada de apoio à decisão — _Banca – Lilian; Banca – Joel_ · Seção: — · _Requer validação_
    - Regra de seleção + ficha por solução; validação com profissionais fica como trabalho futuro.
- [ ] **[Alta]** Decisão 9 — Interseção nas bases do SUS e papel da idade (já tomada; validar) — _Bianca; Claude_ · Seção: — · _Requer validação_
    - Interseção raça/cor x sexo (10 subgrupos) no treino, na penalização e nas métricas; idade em anos como variável de entrada (ajuste de risco clínico); faixa etária só na auditoria raça/cor x sexo x faixa etária (30 subgrupos), nas mesmas predições. Motivos: comparabilidade SIH/SRAG, tamanho dos subgrupos indígenas e a penalização não equalizar erro entre faixas. Documentado em docs/latex/preprocessamento.tex.
- [ ] **[Alta]** Decisão 10 — Recorte principal do SINASC (pré-natal x nascimento) — _Bianca; Claude_ · Seção: 4.1.3 · _Requer validação_
    - Os dois recortes serão rodados. Pré-natal: pergunta clinicamente útil, AUROC ~0,64 (teto da tarefa: variáveis adicionais não ajudam). Nascimento: AUROC ~0,87, mas quase toda da idade gestacional, conhecida junto com o peso (quase tautológico). Levar à Mariana qual é o principal e qual vai para comparação/apêndice. Ver docs/latex/preprocessamento.tex, seção SINASC.

## Escopo e narrativa

- [ ] **[Alta]** Afunilar o escopo no resumo, introdução e objetivos (dados tabulares, classificação binária supervisionada) — _Banca – Lilian_ · Seção: Resumo; 1.3 · _Não iniciado_
    - O leitor só descobre o tipo de dado e de tarefa no Cap. 4. Deixar explícito desde o título/resumo que não há imagem nem texto.
- [ ] **[Alta]** Decidir o alinhamento entre a narrativa (saúde) e os datasets (Adult e COMPAS não são de saúde) — _Banca – Lilian_ · Seção: 1.1; 4.1 · _Requer validação_
    - Opção A: narrativa genérica de fairness em domínios de alto impacto. Opção B: usar só bases de saúde (SUS: SINASC, SIH, SRAG) e retirar Adult/COMPAS ou levá-los a apêndice. Decidir com a orientadora. [dez/2026] Com SIH (2024) e SRAG (2023–2025) prontos, a opção B ficou viável e responde mais diretamente à crítica; levar as duas opções à orientadora (Decisão 1).
- [ ] **[Alta]** Incluir perguntas de pesquisa ou hipóteses na introdução e retomá-las na conclusão — _Banca – Lilian_ · Seção: 1.2; 1.3; Conclusão · _Não iniciado_
    - Prática esperada em tese de doutorado. Cada pergunta deve ter um experimento que a responda.
- [ ] **[Média]** Reestruturar o documento: experimentos preliminares como estudo diagnóstico ou apêndice — _Banca – Lilian; Orientadora_ · Seção: Cap. 4; Cap. 5 · _Não iniciado_
    - Os experimentos atuais motivam a proposta e não a validam. Renomear (ex.: estudo exploratório/diagnóstico) ou mover para apêndice e focar a defesa na proposta implementada.
- [ ] **[Alta]** Escrever a frase-síntese da contribuição original e a resposta à crítica de contribuição integrativa/incremental — _Banca – Joel_ · Seção: 1.4 · _Não iniciado_
    - NSGA, GRL e SHAP já existem isoladamente em fairness. A originalidade precisa estar no tratamento interseccional e no apoio à decisão. Usar como provocação permanente (revisor 2).

## Fundamentação teórica

- [ ] **[Média]** Revisar as afirmações sobre teoremas da impossibilidade — _Banca – Joel_ · Seção: 2.3.4; 3.2.3 · _Não iniciado_
    - Os teoremas mostram incompatibilidade de critérios específicos sob hipóteses específicas, não perda necessária de acurácia. Um modelo subótimo pode melhorar desempenho e equidade ao mesmo tempo.
- [ ] **[Média]** Explicitar que a fronteira de Pareto é contextual ao espaço de busca — _Banca – Joel_ · Seção: 5.1 · _Não iniciado_
    - A fronteira vale para a família de modelos, as perdas e as métricas escolhidas. Pode haver soluções melhores fora desse espaço. Registrar como limitação.
- [ ] **[Média]** Discutir os casos degenerados do Gradient Reversal Layer (GRL) — _Banca – Joel_ · Seção: 5.1 · _Não iniciado_
    - As camadas compartilhadas podem convergir para o ótimo oposto em relação ao atributo sensível. Buscar a literatura sobre isso e prever monitoramento (ex.: acurácia do adversário ao longo do treino).
- [ ] **[Baixa]** Justificar o limite superior λmax do espaço de decisão — _Banca – Lilian_ · Seção: 5.1 (p. 103); 4.3.1 · _Não iniciado_
    - X = [0, λmax]^N. Registrar no texto o critério de escolha de λmax e da faixa 0–4 usada no MLP.
- [ ] **[Alta]** Definir e explicitar o critério de grupo privilegiado/desprivilegiado — _Banca – Lilian_ · Seção: 4.2 (p. 74); 4.4 · _Em andamento_
    - O critério de maior taxa de sucesso gera resultados contraintuitivos em alguns cortes do Adult. Escolher entre a convenção da literatura e a definição estatística pelos dados, justificar e aplicar igual a todos os datasets. [dez/2026] Regra única no código para todas as bases: grupo de referência = maior taxa favorável entre subgrupos com n >= 30 e taxas definidas. Falta justificar no texto (Decisão 2).
- [ ] **[Alta]** Separar viés de mensuração/registro da desigualdade real no desfecho — _Revisor 3 – ERAMIA_ · Seção: 2.3.1; 4.1.3 · _Não iniciado_
    - Desfechos clínicos reais (baixo peso, óbito) não são decisões institucionais. Mitigar viés sobre um rótulo correto apaga uma desigualdade verdadeira. Dizer qual dos dois a auditoria mede e as implicações para a mitigação. [dez/2026] Vale também para SIH e SRAG: óbito é desfecho real. Equalized odds condiciona no desfecho observado e a idade entra como ajuste de risco, o que já é parte da resposta.
- [ ] **[Alta]** Conferir as equações das métricas de dados e citar a origem da CDDL — _Revisor 3 – ERAMIA_ · Seção: 2.3.2.1 · _Não iniciado_
    - CDDL: Wachter, Mittelstadt e Russell (2021); operacionalização no SageMaker Clarify mede composição, não diferença de taxas. Garantir que a definição usada na tese bate com a fórmula citada.
- [ ] **[Média]** Reclassificar Distribuição de Classes e Desbalanceamento como avaliação de desbalanceamento, não como medida de viés — _Orientadora – Mariana_ · Seção: 2.3.2.1; 4.2 · _Não iniciado_
- [ ] **[Média]** Incluir métricas de justiça individual — _Orientadora – Mariana_ · Seção: 2.3.2; 4.3.2 · _Não iniciado_
    - Complementar as métricas de grupo (ex.: consistência por vizinhança).
- [ ] **[Média]** Discutir proxies: no Adult, relacionamento carrega informação de gênero; introduzir o V de Cramér — _Orientadora – Mariana_ · Seção: 4.1.1; 4.4.1 · _Não iniciado_

## Revisão de literatura

- [ ] **[Alta]** Atualizar a revisão de literatura (2024–2026) até o início de 2027 — _Banca – Lilian; Cronograma_ · Seção: Cap. 3 · _Não iniciado_
    - A revisão atual vai até 2024. A área cresce rápido com a regulação de IA. Procurar técnicas parecidas com a proposta, novos datasets e novas métricas.
- [ ] **[Baixa]** Configurar alertas automáticos no Google Scholar para os temas da tese — _Banca – Lilian_ · Seção: — · _Não iniciado_
    - Ex.: intersectional fairness, multi-objective fairness, adversarial debiasing, fairness healthcare.
- [ ] **[Alta]** Levantar os métodos estado da arte (MOO e adversariais) para fairness que servirão de baselines — _Banca – Lilian_ · Seção: Cap. 3; Cap. 5 · _Não iniciado_
    - Revisores vão pedir comparação com métodos publicados que seguem o mesmo caminho.
- [ ] **[Média]** Verificar as versões mais recentes de algoritmos multiobjetivo e justificar a escolha — _Banca – Lilian_ · Seção: 2.4.1; 5.1 · _Não iniciado_
    - Comparar NSGA-II com NSGA-III e variantes posteriores. Justificar por que o algoritmo escolhido é adequado aos dados e ao número de objetivos.
- [ ] **[Alta]** Pesquisar como a literatura de fairness trata bases muito desbalanceadas — _Banca – Lilian_ · Seção: 4.1.3; 5 · _Não iniciado_
    - Under/oversampling, reponderação e variantes com consciência de equidade. A eficácia depende do caso. Base para a decisão sobre o SINASC.
- [ ] **[Média]** Ampliar a bibliografia de fairness interseccional e de epidemiologia perinatal brasileira — _Revisor 3 – ERAMIA_ · Seção: Cap. 2; Cap. 3; 4.4.3 · _Não iniciado_
    - A epidemiologia brasileira sobre desigualdade racial em desfecho perinatal dá magnitudes conhecidas para comparar com os resultados.

## Dados e pré-processamento

- [ ] **[Alta]** Usar dados do SUS atualizados — _Orientadora – Mariana_ · Seção: 4.1.3 · _Em andamento_
    - Ver o link enviado pelo Luís. [dez/2026] Baixados e processados: SIH 2024, SRAG 2023–2025, SINASC 2022–2024. Falta registrar no texto a data de extração.
- [x] **[Alta]** Refazer os experimentos com todas as features (COMPAS, SINASC e demais) no PCAD — _Banca – Lilian; Orientadora – Mariana_ · Seção: 4.1; 4.4 · _Concluído_
    - Hoje ficaram 6 features no COMPAS e 5 no SINASC, o que derrubou o desempenho (ex.: ROC-AUC 0,53). Incluir mais atributos de entrada. [dez/2026] SIH e SRAG rodados no PCAD com as variáveis conhecidas na admissão (etapa 1). Falta rodar COMPAS e SINASC nas versões v2. [15/12/2026] COMPAS v2 ganhou a descrição da acusação (AUROC 0,694 -> 0,701 no teste); SINASC: cinco variáveis adicionais testadas sem ganho (0,634 -> 0,638), não incluídas; documentado no LaTeX. [17/12/2026] Etapa 1 concluída no PCAD com o protocolo uniforme (todas as unidades, sem falhas): COMPAS v2 AUROC 0,73-0,74 (era 0,69 na qualificação); SINASC 2022 inteiro, recorte pré-natal 0,64-0,65 e recorte nascimento 0,86-0,88 (era 0,53). Resultados brutos em results_raw/. Falta: Mariana validar os dois recortes do SINASC (Decisão 10).
- [ ] **[Alta]** Definir a estratégia para o desbalanceamento extremo (90/10) do SINASC — _Banca – Lilian_ · Seção: 4.1.3; 4.4.3 · _Não iniciado_
    - Os modelos passaram a prever só a classe majoritária e as métricas de equidade pareceram perfeitas. Decidir e justificar (amostragem, reponderação, limiar, métricas sensíveis a desbalanceamento). [dez/2026] O mesmo ocorre no SIH e na SRAG: os modelos preveem Alta/Cura para quase todos (recall da classe favorável 0,99–1,00). Decisão generalizada (Decisão 6).
- [ ] **[Alta]** Relatar as perdas da limpeza: quantos registros caíram, por variável e por motivo — _Revisor 3 – ERAMIA_ · Seção: 4.1.3 · _Em andamento_
    - A ausência em raça/cor e evolução não é aleatória. Comparar a distribuição de quem saiu com a de quem ficou e discutir o efeito na disparidade medida. [dez/2026] Concluído para SIH e SRAG (funil de exclusões e ausência por raça/cor em docs/latex/preprocessamento.tex); falta o SINASC. [15/12/2026] SINASC e COMPAS documentados no LaTeX (sem o comparativo quem saiu x quem ficou no SINASC).
- [ ] **[Alta]** Definir as categorias de raça/cor e o tratamento de amarela e indígena — _Revisor 3 – ERAMIA_ · Seção: 4.1.3 · _Em andamento_
    - Black = só preta ou preta + parda (convenção na saúde)? Gestantes indígenas costumam ter os piores indicadores e não podem sumir da análise sem justificativa. [dez/2026] SIH e SRAG mantêm as cinco categorias (amarela e indígena visíveis, com n por subgrupo documentado). Falta decidir o SINASC. [15/12/2026] SINASC v2 mantém as cinco categorias (amarela 11.661; indígena 26.213 em 2022). Falta só decidir se 'Black' agrega preta e parda em alguma análise de comparação com a literatura.
- [x] **[Média]** Rever o corte de idade materna (adolescentes no grupo de referência) — _Revisor 3 – ERAMIA_ · Seção: 4.1.3 · _Concluído_
    - Usar três faixas (ex.: ≤19, 20–34, ≥35), pois adolescentes têm risco elevado de prematuridade e baixo peso. [15/12/2026] O SINASC v2 já usa três faixas: <20, 20–34 e >34 anos.
- [ ] **[Alta]** Conferir o cálculo de escolaridade (grupo desprivilegiado N/A) — _Revisor 3 – ERAMIA_ · Seção: 4.4.3 · _Não iniciado_
    - No artigo, a tabela trazia N/A no grupo desprivilegiado de escolaridade. Verificar se o mesmo ocorre na tese antes de manter a interpretação.
- [ ] **[Baixa]** Registrar a data de extração e a versão dos dados do DATASUS — _Revisor 3 – ERAMIA_ · Seção: 4.1.3 · _Em andamento_
    - O DATASUS republica bases com correções. [dez/2026] A data está no nome dos arquivos baixados (ex.: INFLUD23-<data>); falta uma frase no LaTeX de pré-processamento.
- [ ] **[Média]** Incluir declaração sobre uso de microdados públicos anonimizados e dispensa de CEP — _Revisor 3 – ERAMIA_ · Seção: 4.1 · _Não iniciado_
    - Citar a norma aplicável (Res. CNS 510/2016, art. 1º, parágrafo único) e a LGPD. Confirmar o enquadramento com a orientadora.

## Protocolo experimental

- [ ] **[Alta]** Padronizar o protocolo: CV aninhada e busca de hiperparâmetros também no MLP — _Banca – Lilian_ · Seção: 4.3.1 · _Não iniciado_
    - Hoje o MLP usa arquitetura fixa e CV simples. Mesmo critério para todos os classificadores.
- [ ] **[Alta]** Criar conjunto de validação separado (treino/validação/teste) para a busca multiobjetivo — _Banca – Lilian_ · Seção: 5.1; 5.2 · _Em andamento_
    - A evolução do NSGA deve ser mostrada na validação. O teste fica só para a avaliação final. [21/12/2026] Desenho definido e implementado (utils/splits.py): mesmas 3 dobras externas; 20% do treino de cada dobra vira validação (estratificada por desfecho x subgrupo); aptidão e evolução do NSGA na validação; teste só no fim, sem retreino. Rede adversarial com um λ por cabeça (λ1, λ2). Verificação no COMPAS (scripts/check_adversarial_lambdas.py): λ controla a troca desempenho x equidade, mas λ >= 2 tende a colapsar para predição favorável a todos (solução trivial) e varia muito entre sementes. Documentado em docs/latex/experimentos.tex. Falta: montar o NSGA-II com salvaguarda contra soluções triviais.
- [ ] **[Alta]** Tratar a variabilidade estocástica: múltiplas seeds com média e desvio padrão — _Banca – Joel_ · Seção: 5.1; 5.2 · _Em andamento_
    - O mesmo λ pode dar resultados diferentes conforme a inicialização. Estimar e prever o custo computacional adicional. [dez/2026] Etapa 1 de SIH e SRAG com 5 seeds x 3 dobras (média e desvio). Falta aplicar à proposta.
- [ ] **[Alta]** Usar bootstrap para intervalos de confiança das métricas — _Orientadora – Mariana; Revisor 3 – ERAMIA_ · Seção: 4.2; 4.4 · _Não iniciado_
    - Essencial em subgrupos pequenos (ex.: poucos óbitos por célula no SINAN). [dez/2026] As predições por instância agora são salvas (.preds.parquet): o bootstrap por subgrupo sai sem retreinar, a partir da SRAG e da etapa 2.
- [ ] **[Alta]** Reportar n e número de eventos por subgrupo interseccional, com taxa de sucesso e DI de cada célula — _Revisor 3 – ERAMIA_ · Seção: 4.2; 4.4.3 · _Em andamento_
    - Tabela de subgrupos cruzados contra o grupo de referência. [dez/2026] Contagens por subgrupo e dobra já gravadas, inclusive na auditoria raça/cor x sexo x faixa etária; falta a tabela no texto.
- [ ] **[Média]** Adicionar a coluna DD (disparidade sem condicionamento) nas tabelas de CDDL — _Orientadora – Mariana_ · Seção: 4.2; 4.4 · _Não iniciado_
    - A CDDL só é interpretável comparada à disparidade antes do condicionamento. Mesma fórmula, sobre a base inteira.
- [ ] **[Média]** Comparar diretamente o DI marginal com o DI do pior subgrupo interseccional — _Revisor 3 – ERAMIA_ · Seção: 4.4; 4.5 · _Não iniciado_
    - Já feito no artigo do ERAMIA: levar para a tese.
- [ ] **[Alta]** Usar as métricas interseccionais da Seção 2.3.3.2 nos experimentos — _Orientadora – Mariana_ · Seção: 2.3.3.2; 4.3.2; 5 · _Não iniciado_
- [ ] **[Alta]** Comparar a função de perda otimizando atributos isolados e interseções — _Orientadora – Mariana_ · Seção: 5.1 · _Não iniciado_
- [ ] **[Alta]** Comparar a proposta com os baselines estado da arte levantados — _Banca – Lilian_ · Seção: Cap. 5; Cap. de resultados · _Não iniciado_
    - Depende do levantamento de baselines na revisão.
- [ ] **[Alta]** Definir o número de objetivos e o algoritmo (NSGA-II vs NSGA-III), com experimento incremental — _Banca – Lilian_ · Seção: 5.1 · _Não iniciado_
    - Desempenho + 2 atributos sensíveis já são 3 objetivos. Testar uma versão simples e ir acrescentando objetivos para ver o efeito.
- [ ] **[Baixa]** Avaliar eficiência computacional como objetivo e alternativas adaptativas não evolutivas — _Banca – Joel_ · Seção: 5.2 · _Não iniciado_
    - Métodos que mantêm um conjunto de soluções e focam nas regiões sub-representadas do espaço de preferência.

## Proposta (arquitetura)

- [ ] **[Alta]** Rever a estratégia de SHAP com os atributos protegidos removidos da entrada — _Banca – Lilian; Banca – Joel_ · Seção: 5.1; 2.5.2 · _Não iniciado_
    - Sem os atributos na entrada, o SHAP não mostra a influência deles. Definir alternativa (ex.: manter atributos no modelo explicado, analisar proxies ou a representação compartilhada).
- [ ] **[Alta]** Criar estratégia para selecionar uma ou poucas soluções da fronteira de Pareto para o profissional — _Banca – Lilian; Banca – Joel_ · Seção: 5.1 · _Não iniciado_
    - Uma fronteira com dezenas de pontos não ajuda o profissional de saúde. Camada de apoio à decisão (ex.: critério de seleção, restrições de equidade, preferências do usuário).
- [ ] **[Alta]** Investigar quando a mitigação marginal falha e como controlar a dependência residual interseccional — _Banca – Joel_ · Seção: 5.1 · _Não iniciado_
    - Possível contribuição central. Ideia: adversários marginais de baixo custo + auditor de disparidade conjunta que só adiciona pressão quando há resíduo interseccional.
- [ ] **[Alta]** Prever salvaguardas contra soluções que otimizam só as margens ou triviais — _Banca – Joel_ · Seção: 5.1; 5.2 · _Não iniciado_
    - Ex.: modelo que prevê sempre a classe majoritária (caso SINASC). Incluir checagens de soluções degeneradas na fronteira. [dez/2026] Observado na etapa 1 de SIH e SRAG; ligado à Decisão 6.

## Visualização e reprodutibilidade

- [ ] **[Média]** Incluir mapa de calor da taxa de sucesso por subgrupo (ex.: raça × escolaridade) — _Revisor 3 – ERAMIA_ · Seção: 4.2; 4.4.3 · _Não iniciado_
- [ ] **[Média]** Publicar o repositório de código (anônimo na submissão, real após o aceite) — _Revisor 3 – ERAMIA_ · Seção: 4.3; Apêndice · _Em andamento_
    - Para revisão duplo-cega usar Anonymous GitHub. [dez/2026] Resultados brutos exportados em CSV com proveniência (scripts/export_raw_csv.py, results_raw/); predições para depósito com DOI (Zenodo).
- [ ] **[Baixa]** Revisar nomenclatura das tabelas (Proxy Variable → Conditioning Variable) e erros de digitação — _Revisor 3 – ERAMIA_ · Seção: 4.2; 4.4 · _Não iniciado_
    - Proxy é a variável que substitui o atributo protegido, não a de estratificação.
- [ ] **[Alta]** Arquivar os resultados brutos com proveniência e depositar as predições com DOI — _Bianca; Claude_ · Seção: 4.3; Apêndice · _Em andamento_
    - Cada unidade grava commit, versões, máquina, job e impressão digital dos dados. CSVs pequenos no repositório (results_raw/); predições (centenas de MB) no Zenodo. A etapa 1 do SIH não tem predições nem proveniência: declarar na metodologia.

## Administrativo e cronograma

- [ ] **[Média]** Receber e incorporar os comentários escritos da Lilian no PDF — _Banca – Lilian_ · Seção: — · _Não iniciado_
    - Ela vai enviar o texto anotado com as páginas exatas.
- [ ] **[Baixa]** Conversar com o Joel sobre a abordagem multiobjetivo adaptativa (possível colaboração) — _Banca – Joel; Orientadora – Mariana_ · Seção: — · _Não iniciado_
- [ ] **[Alta]** Implementar e avaliar a arquitetura proposta (experimentos nov/2026 a jun/2027) — _Cronograma_ · Seção: 5.3 · _Não iniciado_
- [ ] **[Alta]** Submeter artigo Qualis A3 (mai–ago/2027) — _Cronograma_ · Seção: 5.3 · _Não iniciado_
    - Requisito para a defesa.
- [ ] **[Média]** Agradecer o PCAD nas publicações e enviar os DOIs — _Uso do PCAD_ · Seção: — · _Em andamento_
    - Exigência do uso do cluster. [dez/2026] PCAD em uso (etapa 1 de SIH e SRAG).
- [ ] **[Alta]** Escrever a tese e defender (nov/2027) — _Cronograma_ · Seção: 5.3 · _Não iniciado_
