# Issues iniciais para o Linear: revisão de literatura (jan/2027)

Sugestão de organização no Linear:
- **Projeto:** "Revisão de literatura — Cap. 3", de 04/01/2027 a 31/03/2027.
- **Milestones:** Preparação (08/01), Busca (22/01), Triagem (29/01), Extração (12/03) e Redação (31/03).
- **Labels:** `revisao`, mais o eixo quando fizer sentido (`eixo-1`, `eixo-2`, …).
- **Estimativa:** está em horas. Se o seu workspace usa pontos, considere 1 ponto = 1 h.

Os IDs (T01…) são os mesmos do CSV do Notion. As issues seguintes (T10–T26) podem ser criadas no início de fevereiro, quando a triagem estiver fechada.

**Recorte do corpus:** trabalhos publicados de 01/01/2023 a **31/12/2026**. Um artigo *online first* com volume de 2027 entra se a data de publicação online for até 31/12/2026.

---

## T01 · Validar o kit e o cronograma com a orientadora
**Prazo:** 08/01 · **Estimativa:** 0,5 h · **Milestone:** Preparação

Enviar à Mariana o `kit_atualizacao_revisao.md` e o cronograma (jan–mar), pedindo validação de três pontos:
- o tipo de revisão (narrativa estruturada, com busca reprodutível só no núcleo);
- as bases escolhidas;
- o teto de 40–60 artigos.

**Pronto quando:** houver aprovação ou os ajustes estiverem anotados no kit (seção 0 ou C).

---

## T02 · Configurar o Zotero
**Prazo:** 08/01 · **Estimativa:** 1 h · **Milestone:** Preparação

- [ ] Criar a coleção `Revisao2027`, com as subcoleções `E1`…`E8`, `Sementes` e `Triagem`.
- [ ] Instalar o Better BibTeX e definir o padrão de chave igual ao do `.bib` da tese.
- [ ] Ativar a exportação automática da coleção para um `.bib` separado. Não misturar com o `.bib` da tese antes da verificação.
- [ ] (Opcional) Criar a revisão no Rayyan, se preferir fazer a triagem pela tela.

**Pronto quando:** um item importado aparecer no `.bib` exportado com a chave no padrão.

---

## T03 · Verificar as 18 referências-semente marcadas [verificar]
**Prazo:** 08/01 · **Estimativa:** 2 h · **Milestone:** Preparação · **Depende de:** T02

Para cada linha da aba `Sementes` com status `verificar`:
- [ ] Localizar o DOI ou o registro oficial (Crossref, DBLP para venues de computação, PubMed para saúde).
- [ ] Conferir autores, ano, título e venue. Se algo divergir do kit, corrigir a planilha e anotar a correção.
- [ ] Importar no Zotero pelo DOI. Não digitar à mão.
- [ ] Mudar o status para `ok` ou `não encontrado`. Um item `não encontrado` não é citado.
- [ ] Para as linhas genéricas ("literatura de…", eixos 3, 6 e 7), marcar `resolver na busca`.

Atenção: Begley et al. (2020) está marcado como **incerto**. Se não aparecer em 10 minutos, desista dele e anote.

**Pronto quando:** nenhuma linha da aba `Sementes` estiver com status `verificar`.

---

## T04 · Criar alertas no Google Scholar e no Scopus
**Prazo:** 08/01 · **Estimativa:** 0,5 h · **Milestone:** Preparação

- [ ] Criar os três alertas do Scholar listados no kit (seção C.7).
- [ ] (Opcional) Salvar as strings no Scopus com alerta mensal, depois de T05.
- [ ] Criar no e-mail um filtro que mande os alertas para uma pasta `Revisao`. Ler a pasta uma vez por mês, e não a cada chegada.

**Pronto quando:** os três alertas estiverem ativos.

---

## T05 · Calibrar as strings E1–E3 no Scopus
**Prazo:** 15/01 · **Estimativa:** 2 h · **Milestone:** Busca · **Depende de:** T01

Rodar cada string do kit (seção C.4), com o bloco B0 e o filtro `PUBYEAR > 2022 AND PUBYEAR < 2027`.
- [ ] Se um eixo passar de ~300 resultados, apertar o bloco de método. Se ficar abaixo de ~30, afrouxar.
- [ ] **Teste de sensibilidade:** confirmar que as sementes de 2023 ou posteriores do eixo aparecem nos resultados. Se uma semente conhecida não aparecer, a string está perdendo artigos relevantes.
- [ ] Registrar na aba `Log_buscas` cada versão da string, com data, base, string exata e número de resultados.

**Pronto quando:** cada eixo tiver uma versão final registrada entre ~30 e ~300 resultados, recuperando as sementes.

---

## T06 · Adaptar as strings para ACM DL e arXiv
**Prazo:** 15/01 · **Estimativa:** 1 h · **Milestone:** Busca · **Depende de:** T05

- [ ] **ACM DL:** busca avançada em Title + Abstract, com os mesmos blocos e o filtro de 2023 a 2026.
- [ ] **arXiv:** categorias `cs.LG`, `cs.CY`, `stat.ML` e `cs.NE`, data de submissão de 01/01/2023 a 31/12/2026.
- [ ] Registrar as duas versões no `Log_buscas`.

**Pronto quando:** as duas bases tiverem uma string final registrada.

---

## T07 · Rodar as buscas do núcleo e exportar
**Prazo:** 22/01 · **Estimativa:** 1,5 h · **Milestone:** Busca · **Depende de:** T06

- [ ] Rodar as versões finais no Scopus, no ACM e no arXiv no **mesmo dia**, e registrar essa data.
- [ ] Exportar em RIS ou BibTeX, com o resumo incluído, e guardar os arquivos brutos em `docs/revisao_literatura/buscas/AAAA-MM-DD_base_eixo.ris`.
- [ ] Importar no Zotero, nas subcoleções `E1`, `E2` e `E3`.

**Pronto quando:** os arquivos brutos estiverem salvos e as contagens por base e eixo estiverem no `Log_buscas`.

Observação: o Scopus indexa com atraso, então em janeiro ainda faltarão artigos de dez/2026. A T18, em março, roda as mesmas strings de novo só para 2026 e fecha essa lacuna.

---

## T08 · Deduplicar e registrar as contagens do fluxograma
**Prazo:** 22/01 · **Estimativa:** 1 h · **Milestone:** Busca · **Depende de:** T07

- [ ] Usar a função de duplicados do Zotero (ou a do Rayyan) e manter a versão publicada mais completa (critério E6).
- [ ] Registrar o número de identificados por base, de duplicados removidos e de registros únicos para triagem.
- [ ] Copiar os registros únicos para a aba `Triagem`, com ID, título, ano e eixo.

**Pronto quando:** a aba `Triagem` estiver populada e os números estiverem anotados para o fluxograma.

---

## T09 · Triagem por título e resumo (eixos 1–3)
**Prazo:** 29/01 · **Estimativa:** 4 h · **Milestone:** Triagem · **Depende de:** T08

- [ ] Fazer uma única passada, gastando ~1 min por registro. Cada registro recebe `incluir`, `excluir` (com o código I/E do kit, seção C.5) ou `talvez`.
- [ ] Não abrir o PDF nesta etapa.
- [ ] Separar os casos `talvez` para discutir com a orientadora em uma única conversa.
- [ ] Se passar de 4 h, parar e voltar à T05 para apertar a string, em vez de continuar triando.

**Pronto quando:** todo registro tiver decisão e código, e os totais estiverem registrados.
