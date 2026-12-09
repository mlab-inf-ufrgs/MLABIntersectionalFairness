"""
export_raw_csv.py — Exporta os resultados brutos de uma execução em CSV, para arquivamento
==========================================================================================

Lê os shards de `run_experiments.py --shard-dir ...` (um conjunto por unidade: dataset, modelo,
configuração, fold, semente) e grava em --out-dir tabelas em formato aberto, sem nenhuma
agregação entre folds ou sementes:

    unidades.csv       1 linha por unidade: métricas globais do fold de teste, hiperparâmetros
                       escolhidos, falha, data e proveniência (commit, versões, máquina, job,
                       impressão digital dos dados), quando gravada
    subgrupos.csv      1 linha por subgrupo da interseção principal (ex.: raça/cor x sexo) por unidade
    auditoria.csv      idem para a interseção de auditoria (ex.: raça/cor x sexo x faixa etária)
    predicoes.csv.gz   1 linha por pessoa do fold de teste por unidade: row (índice da base
                       processada carregada), y_true, y_pred, score_fav (só com --with-preds)
    LEIAME.txt         origem, data, contagens e o significado das colunas-chave
    SHA256SUMS.txt     somas SHA-256 de cada arquivo, para verificar a integridade da cópia

As tabelas pequenas (unidades, subgrupos, auditoria) podem ir para o repositório
(results_raw/<execução>/). As predições são grandes demais para o git (centenas de MB por base):
ficam fora dele e são depositadas com DOI (ex.: Zenodo) junto com a publicação.

Os parquets dos shards não são alterados.

Uso
---
  python scripts/export_raw_csv.py --shard-dir runs/srag/shards --out-dir results_raw/srag
  python scripts/export_raw_csv.py --shard-dir runs/srag/shards --out-dir results_raw/srag \
      --with-preds --preds-out-dir runs/srag/arquivo
"""

import argparse
import glob
import gzip
import hashlib
import os
import sys
from datetime import datetime, timezone

import pandas as pd

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

KIND_FILES = {"subgroups": "subgrupos.csv", "audit": "auditoria.csv"}
CSV_OPTS = dict(index=False, encoding="utf-8", lineterminator="\n", float_format="%.10g")


def _stem(path):
    return os.path.basename(path).rsplit(".", 2)[0]


def _concat(paths, with_stem=False):
    frames = []
    for p in paths:
        df = pd.read_parquet(p)
        if df.empty:
            continue
        if with_stem:
            df.insert(0, "unidade", _stem(p))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--with-preds", action="store_true", help="Exporta também predicoes.csv.gz.")
    ap.add_argument("--preds-out-dir", default=None,
                    help="Pasta das predições (padrão: --out-dir). Use uma pasta fora do git.")
    args = ap.parse_args()

    done = sorted(glob.glob(os.path.join(args.shard_dir, "*.metrics.parquet")))
    if not done:
        sys.exit(f"Nenhum shard concluído (*.metrics.parquet) em {args.shard_dir}")
    stems = {_stem(p) for p in done}          # só unidades concluídas
    os.makedirs(args.out_dir, exist_ok=True)
    written = []

    units = _concat(done, with_stem=True).sort_values("unidade")
    path = os.path.join(args.out_dir, "unidades.csv")
    units.to_csv(path, **CSV_OPTS)
    written.append((path, len(units)))

    for kind, fname in KIND_FILES.items():
        paths = [p for p in sorted(glob.glob(os.path.join(args.shard_dir, f"*.{kind}.parquet")))
                 if _stem(p) in stems]
        df = _concat(paths, with_stem=True)
        if df.empty:
            continue
        path = os.path.join(args.out_dir, fname)
        df.to_csv(path, **CSV_OPTS)
        written.append((path, len(df)))

    if args.with_preds:
        pdir = args.preds_out_dir or args.out_dir
        os.makedirs(pdir, exist_ok=True)
        path = os.path.join(pdir, "predicoes.csv.gz")
        paths = [p for p in sorted(glob.glob(os.path.join(args.shard_dir, "*.preds.parquet")))
                 if _stem(p) in stems]
        n = 0
        # Uma unidade por vez, anexando ao mesmo arquivo: não carrega tudo na memória.
        with open(path, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as gz:
                for i, p in enumerate(paths):
                    df = pd.read_parquet(p)
                    df.insert(0, "unidade", _stem(p))
                    gz.write(df.to_csv(header=(i == 0), **CSV_OPTS).encode("utf-8"))
                    n += len(df)
        written.append((path, n))
        print(f"[OK] predições de {len(paths)} unidades ({len(stems) - len(paths)} sem arquivo de predições)")

    leiame = os.path.join(args.out_dir, "LEIAME.txt")
    with open(leiame, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "Resultados brutos exportados por scripts/export_raw_csv.py\n"
            f"Origem: {os.path.abspath(args.shard_dir)}\n"
            f"Exportado em: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
            f"Unidades concluídas: {len(stems)}\n\n"
            "unidade = <dataset>_<atributos>__<modelo>__<configuração>__fold<k>__seed<s>; liga as tabelas.\n"
            "Classe 1 = desfecho favorável (SIH: Alta; SRAG: Cura). Métricas por fold de teste, sem agregação.\n"
            "Taxas indefinidas (subgrupo sem a classe no fold) aparecem vazias.\n"
            "row (predições) = índice da linha na base processada como carregada pelo registro da tese\n"
            "(utils/thesis_datasets.py), depois da amostragem com semente fixa quando houver.\n"
            "Proveniência (unidades.csv, quando presente): git_commit, git_dirty, versões, hostname,\n"
            "slurm_job, data_fingerprint (hash dos dados modelados).\n\n"
            "Arquivos:\n" + "".join(f"  {os.path.basename(p)}: {n} linhas\n" for p, n in written)
        )
    sums = os.path.join(args.out_dir, "SHA256SUMS.txt")
    with open(sums, "w", encoding="utf-8", newline="\n") as f:
        for p, _ in written + [(leiame, 0)]:
            f.write(f"{_sha256(p)}  {os.path.relpath(p, args.out_dir).replace(os.sep, '/')}\n")

    for p, n in written:
        print(f"[OK] {p}: {n} linhas, {os.path.getsize(p) / 2**20:.1f} MB")
    print(f"[OK] {leiame}\n[OK] {sums}")


if __name__ == "__main__":
    main()
