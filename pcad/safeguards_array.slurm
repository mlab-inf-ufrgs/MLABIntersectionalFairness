#!/bin/bash
# Comparação de salvaguardas contra soluções triviais (etapa 2, antes do NSGA): uma tarefa do
# array por base (no SIH, por capítulo). Cada tarefa roda scripts/compare_safeguards.py: grade de
# 49 pares (λ1, λ2) x 3 sementes x {sem pesos, pesos de classe} = 294 redes adversariais, treinadas
# no ajuste (amostra estratificada de até 100 mil casos do treino da dobra 1) e avaliadas só na
# validação. O teste não é usado.
#
# Antes de enviar: git pull no PCAD, sem alterações locais.
#
# Exemplo (na raiz do repositório, no PCAD):
#   python -c "import sys; sys.path.insert(0,'.'); import scripts.run_experiments as rx; \
#       rx.load_registry('thesis'); print('\n'.join(rx.EXPERIMENT_CONFIG))" > pcad/units_salvaguardas.txt
#   wc -l pcad/units_salvaguardas.txt          # 25 (9 bases, com o SIH em 17 capítulos)
#   mkdir -p runs/salvaguardas/logs
#   sbatch --array=1-25 pcad/safeguards_array.slurm
#
# Acompanhar / trazer de volta:
#   ls runs/salvaguardas/*_resumo.csv | wc -l   # meta: 25
#   grep -l "Traceback\|Error" runs/salvaguardas/logs/*.out
#   (na máquina local) scp dos *_resumo.csv e *_solucoes.csv para data/results_thesis/salvaguardas/
#   As probabilidades (*_probas.parquet) ficam no PCAD; servem para reanalisar com --reuse.
#
# Grade log (22/12/2026; λ em {0; 0,001; 0,003; 0,01; 0,03; 0,1; 0,3; 1; 3; 8}, 100 pares, 600 redes;
# estimativa: o dobro do tempo da grade linear, até ~1 h por tarefa):
#   mkdir -p runs/salvaguardas_log/logs
#   sbatch --array=1-25 --exclude=bali2,draco5 --export=ALL,GRID=log,OUT=runs/salvaguardas_log \
#       --output=runs/salvaguardas_log/logs/%A_%a.out --error=runs/salvaguardas_log/logs/%A_%a.err \
#       pcad/safeguards_array.slurm
#
# Nós: em 21/12/2026, os nós bali2 e draco5 derrubaram redes do PyTorch com SIGILL (instrução
# ilegal) em algumas bases (SIH cap. 21, SRAG); as mesmas tarefas concluíram em hype1-4 e draco4/6.
# Ao reenviar uma tarefa com SIGILL: sbatch --array=N --exclude=bali2,draco5 pcad/safeguards_array.slurm
# Em 23/12/2026 draco2 e draco7 fizeram o mesmo (grade log, SIH cap. 16 e SRAG). Para PyTorch,
# preferir --partition=hype (hype1-5 nunca falharam).
#
# Tempo: no COMPAS (3,6 mil casos no ajuste), 294 redes levaram 6,7 min em série na máquina local.
# Com 100 mil casos e 16 redes em paralelo por nó, a estimativa é de 15 a 40 min por tarefa.

#SBATCH --job-name=salvaguardas
#SBATCH --partition=hype,tupi,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=short
#SBATCH --time=03:00:00
#SBATCH --output=runs/salvaguardas/logs/%A_%a.out
#SBATCH --error=runs/salvaguardas/logs/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ~/venvs/tese/bin/activate

UNITS=${UNITS:-pcad/units_salvaguardas.txt}
GRID=${GRID:-linear}                                    # linear (49 pares) ou log (100 pares)
OUT=${OUT:-runs/salvaguardas}
THREADS=${THREADS:-2}                                   # threads do PyTorch por rede
CPUS=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK}}
JOBS=$(( CPUS / THREADS ))
[ "${JOBS}" -ge 1 ] || JOBS=1
export OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS} OPENBLAS_NUM_THREADS=${THREADS}

DATASET=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${UNITS}")
echo "[salvaguardas ${SLURM_ARRAY_TASK_ID}] ${DATASET}: ${JOBS} redes em paralelo x ${THREADS} threads @ $(hostname) $(date -Is)"
echo "commit $(git rev-parse HEAD) alterações locais: $(git status --porcelain --untracked-files=no | wc -l)"

python scripts/compare_safeguards.py --dataset "${DATASET}" --fold 0 --seeds 42 43 44 \
    --sample 100000 --grid "${GRID}" --jobs "${JOBS}" --threads "${THREADS}" --out-dir "${OUT}"

echo "[salvaguardas ${SLURM_ARRAY_TASK_ID}] fim $(date -Is)"
