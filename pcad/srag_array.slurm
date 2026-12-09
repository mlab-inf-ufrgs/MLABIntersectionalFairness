#!/bin/bash
# Etapa 1 dos experimentos da SRAG (SIVEP-Gripe 2023-2025, 689 mil hospitalizações) no PCAD:
#   RandomForest e XGBoost (5 métricas de otimização cada) e FairMLP com λ fixo (5 valores),
#   1 base x 3 dobras x 5 sementes = 225 unidades (uma por linha de pcad/units_srag.txt).
# Mesma lógica do pcad/sih_array.slurm: cada job do array pega uma FATIA das unidades (linhas
# t, t+N, t+2N, ...) e roda PARALLEL unidades ao mesmo tempo; unidades concluídas são puladas,
# então se um job cair basta reenviar o mesmo array.
#
# Cada unidade grava em runs/srag/shards/:
#   .metrics (métricas globais + proveniência: commit, versões, impressão digital dos dados),
#   .subgroups (raça/cor x sexo), .audit (raça/cor x sexo x faixa etária) e
#   .preds (predições por instância do fold de teste, ~1,6 MB por unidade).
#
# Preparação: mesmo ambiente do SIH (~/venvs/tese). Antes de enviar, o repositório no PCAD deve
# estar no commit que se quer registrar (git pull) e SEM alterações locais: git_dirty fica
# gravado em cada shard. A base processada (data/processed/thesis/srag_v2/) vem pelo git.
#
# Envio (na raiz do repositório, no PCAD):
#   python scripts/run_experiments.py --registry thesis --print-units --datasets srag_v2 \
#       --seeds 42 43 44 45 46 > pcad/units_srag.txt          # 225 linhas
#   mkdir -p runs/srag/logs        # o Slurm não cria a pasta dos logs
#   sbatch --array=1-15 pcad/srag_array.slurm
#
# Acompanhar / juntar / trazer de volta:
#   ls runs/srag/shards/*.metrics.parquet | wc -l      # meta: 225
#   python scripts/collect_results.py --shard-dir runs/srag/shards --out-dir runs/srag/results --expected-folds 3
#   python scripts/export_raw_csv.py --shard-dir runs/srag/shards --out-dir results_raw/srag \
#       --with-preds --preds-out-dir runs/srag/arquivo      # CSVs brutos (ver o docstring)
#   (na máquina local) rsync -av pcad:<repo>/runs/srag/ runs/srag/     # guardar os shards brutos
#   (na máquina local) rsync -av pcad:<repo>/results_raw/srag/ results_raw/srag/   # e commitar
#
# Tempo e memória medidos em 05/12/2026 (máquina local, 4 núcleos, base inteira, 1 unidade):
#   RandomForest 19,4 min, XGBoost 11,8 min, FairMLP 2,4 min; pico de memória 1,7 GB em todos.
#   Por semente: 15x19,4 + 15x11,8 + 15x2,4 ≈ 8,4 h de unidade; 5 sementes ≈ 42 h de unidade.
#   Com 8 jobs rodando x 8-10 unidades em paralelo: ~1-2 h de parede. Predições: ~1,6 MB por
#   unidade (~360 MB no total).

#SBATCH --job-name=srag
#SBATCH --partition=hype,tupi,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=medium
#SBATCH --time=12:00:00
#SBATCH --output=runs/srag/logs/%A_%a.out
#SBATCH --error=runs/srag/logs/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ~/venvs/tese/bin/activate

UNITS=pcad/units_srag.txt
THREADS=4                                              # núcleos por unidade
# O nó vem inteiro (32-40 núcleos). Memória medida: pico de 1,7 GB por unidade; 4 GB dá mais que
# o dobro de folga (como no SIH). Para mudar sem editar: sbatch --export=ALL,MEM_PER_UNIT_GB=6 ...
CPUS=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK}}
MEM_PER_UNIT_GB=${MEM_PER_UNIT_GB:-4}
MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
BY_CPU=$(( CPUS / THREADS ))
BY_MEM=$(( (MEM_GB - 4) / MEM_PER_UNIT_GB ))           # 4 GB de folga para o sistema
PARALLEL=$(( BY_CPU < BY_MEM ? BY_CPU : BY_MEM ))
[ "${PARALLEL}" -ge 1 ] || PARALLEL=1
TOTAL=$(wc -l < "${UNITS}")
N=${SLURM_ARRAY_TASK_COUNT:-1}
T=$(( SLURM_ARRAY_TASK_ID - ${SLURM_ARRAY_TASK_MIN:-1} + 1 ))

echo "[job ${T}/${N}] linhas ${T}, $((T + N)), ... de ${TOTAL}; ${PARALLEL} em paralelo (${CPUS} núcleos, ${MEM_GB} GB) @ $(hostname) $(date -Is)"

run_line() {
    local line=$1
    local args
    args=$(sed -n "${line}p" "${UNITS}")
    python scripts/run_experiments.py --registry thesis \
        --shard-dir runs/srag/shards --n-jobs "${THREADS}" ${args} \
        > "runs/srag/logs/unit_${line}.log" 2>&1 \
        && echo "[unit ${line}] ok $(date -Is)" \
        || echo "[unit ${line}] ERRO (ver runs/srag/logs/unit_${line}.log) $(date -Is)"
}
export -f run_line
export UNITS THREADS

seq "${T}" "${N}" "${TOTAL}" | xargs -P "${PARALLEL}" -I{} bash -c 'run_line {}'

echo "[job ${T}/${N}] fim $(date -Is)"
