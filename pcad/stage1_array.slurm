#!/bin/bash
# Etapa 1 (modelos de referência) para QUALQUER base do registro da tese, com o protocolo uniforme:
#   RandomForest e XGBoost (5 métricas de otimização cada, busca interna) e FairMLP com λ fixo
#   (5 valores), 3 dobras externas: 45 unidades por base e semente, 225 com 5 sementes.
# Mesma lógica dos scripts do SIH e da SRAG: cada job do array pega uma FATIA das unidades (linhas
# t, t+N, ...) e roda PARALLEL unidades ao mesmo tempo; unidades concluídas são puladas, então se um
# job cair basta reenviar o mesmo comando.
#
# Cada unidade grava em runs/<RUN>/shards/: .metrics (com proveniência), .subgroups, .audit (quando a
# base tem interseção de auditoria) e .preds (predições por instância do fold de teste).
#
# Antes de enviar: git pull no PCAD, sem alterações locais (git_dirty fica gravado em cada shard).
#
# Exemplo (na raiz do repositório, no PCAD):
#   RUN=bases_gerais
#   python scripts/run_experiments.py --registry thesis --print-units \
#       --datasets adult acsincome acspubliccoverage compas_v2 intersectional_bias \
#       --seeds 42 43 44 45 46 > pcad/units_${RUN}.txt
#   mkdir -p runs/${RUN}/logs
#   sbatch --job-name=${RUN} --output=runs/${RUN}/logs/%A_%a.out --error=runs/${RUN}/logs/%A_%a.err \
#       --export=ALL,RUN=${RUN} --qos=short --time=04:00:00 --array=1-15 pcad/stage1_array.slurm
#
# Bases grandes (SINASC inteiro, 2,47 milhões): use --qos=medium --time=12:00:00 --array=1-15.
# MEDIÇÕES (15/12/2026, máquina local, 4 núcleos, SINASC 2022 inteiro, recorte pré-natal, 1 unidade):
#   RandomForest 50,4 min, XGBoost 18,0 min, FairMLP 8,1 min; pico de memória 1,5-1,8 GB (4 GB por
#   unidade dá folga). Por recorte: ~19 h de unidade por semente, ~96 h com 5 sementes; os dois
#   recortes ~190-230 h. Predições: ~2,8 MB por unidade (~1,3 GB nas 450 unidades).
#
# Juntar / exportar / trazer de volta: ver pcad/srag_array.slurm (trocar srag por ${RUN}).
#
# BASELINES DE EQUIDADE (benchmark, fase B; mesmo script, mesmas dobras e sementes): gere as
# unidades com --only baseline. São 10 configurações x 3 dobras x 5 sementes = 150 unidades por base
# (Reweighing-XGB, ThresholdOpt-XGB x2, Zhang2018 x4, GerryFair x3; ver BASELINES em
# scripts/run_experiments.py). Exemplo:
#   RUN=baselines_gerais
#   python scripts/run_experiments.py --registry thesis --only baseline --print-units \
#       --datasets adult acsincome acspubliccoverage compas_v2 intersectional_bias \
#       --seeds 42 43 44 45 46 > pcad/units_${RUN}.txt          # 750 linhas
# Grupos sugeridos: baselines_gerais (acima), baselines_srag (srag_v2, 150),
# baselines_sinasc (sinasc_v2_prenatal sinasc_v2_nascimento, 300; --qos=medium) e
# baselines_sih (os 17 capítulos sih_v2_2024_capNN, 2.550).
# MEDIÇÕES (21/12/2026, local, 4 núcleos, COMPAS, 1 unidade): Reweighing-XGB e ThresholdOpt-XGB
#   ~25 s (dominados pela busca do XGBoost), Zhang2018 ~6 s, GerryFair ~3 s.
#
# SIGILL provável: em 22/12/2026, 12 unidades do Zhang2018 (PyTorch) morreram sem traceback;
#   reenviar só com --partition=hype (unidades prontas são puladas).
#
# MODELOS BÁSICOS (benchmark, fase A; 23/12/2026): LogisticRegression, DecisionTree e NaiveBayes,
# 5 métricas x 3 dobras x 5 sementes = 225 unidades por base; as 25 bases de uma vez = 5.625:
#   RUN=basicos
#   python scripts/run_experiments.py --registry thesis --only standard --print-units \
#       --models LogisticRegression DecisionTree NaiveBayes \
#       --datasets adult acsincome acspubliccoverage compas_v2 intersectional_bias srag_v2 \
#       sinasc_v2 sih_v2_2024 --seeds 42 43 44 45 46 > pcad/units_${RUN}.txt   # 5625 linhas
#   sbatch ... --qos=medium --time=12:00:00 --array=1-8 --exclude=bali2,draco5 pcad/stage1_array.slurm
# MEDIÇÃO (local, COMPAS, fold 0, roc_auc): as três juntas ~16 s.

#SBATCH --partition=hype,tupi,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ~/venvs/tese/bin/activate

: "${RUN:?defina RUN (ex.: --export=ALL,RUN=bases_gerais)}"
UNITS=${UNITS:-pcad/units_${RUN}.txt}
THREADS=${THREADS:-4}                                  # núcleos por unidade
MEM_PER_UNIT_GB=${MEM_PER_UNIT_GB:-4}
CPUS=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK}}
MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
BY_CPU=$(( CPUS / THREADS ))
BY_MEM=$(( (MEM_GB - 4) / MEM_PER_UNIT_GB ))           # 4 GB de folga para o sistema
PARALLEL=$(( BY_CPU < BY_MEM ? BY_CPU : BY_MEM ))
[ "${PARALLEL}" -ge 1 ] || PARALLEL=1
TOTAL=$(wc -l < "${UNITS}")
N=${SLURM_ARRAY_TASK_COUNT:-1}
T=$(( SLURM_ARRAY_TASK_ID - ${SLURM_ARRAY_TASK_MIN:-1} + 1 ))
mkdir -p "runs/${RUN}/logs"

echo "[${RUN} job ${T}/${N}] linhas ${T}, $((T + N)), ... de ${TOTAL}; ${PARALLEL} em paralelo (${CPUS} núcleos, ${MEM_GB} GB) @ $(hostname) $(date -Is)"

run_line() {
    local line=$1
    local args
    args=$(sed -n "${line}p" "${UNITS}")
    python scripts/run_experiments.py --registry thesis \
        --shard-dir "runs/${RUN}/shards" --n-jobs "${THREADS}" ${args} \
        > "runs/${RUN}/logs/unit_${line}.log" 2>&1 \
        && echo "[unit ${line}] ok $(date -Is)" \
        || echo "[unit ${line}] ERRO (ver runs/${RUN}/logs/unit_${line}.log) $(date -Is)"
}
export -f run_line
export UNITS THREADS RUN

seq "${T}" "${N}" "${TOTAL}" | xargs -P "${PARALLEL}" -I{} bash -c 'run_line {}'

echo "[${RUN} job ${T}/${N}] fim $(date -Is)"
