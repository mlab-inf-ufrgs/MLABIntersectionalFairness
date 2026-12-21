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
THREADS=${THREADS:-2}                                   # threads do PyTorch por rede
CPUS=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK}}
JOBS=$(( CPUS / THREADS ))
[ "${JOBS}" -ge 1 ] || JOBS=1
export OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS} OPENBLAS_NUM_THREADS=${THREADS}

DATASET=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${UNITS}")
echo "[salvaguardas ${SLURM_ARRAY_TASK_ID}] ${DATASET}: ${JOBS} redes em paralelo x ${THREADS} threads @ $(hostname) $(date -Is)"
echo "commit $(git rev-parse HEAD) alterações locais: $(git status --porcelain --untracked-files=no | wc -l)"

python scripts/compare_safeguards.py --dataset "${DATASET}" --fold 0 --seeds 42 43 44 \
    --sample 100000 --jobs "${JOBS}" --threads "${THREADS}" --out-dir runs/salvaguardas

echo "[salvaguardas ${SLURM_ARRAY_TASK_ID}] fim $(date -Is)"
