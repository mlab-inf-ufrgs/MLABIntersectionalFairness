"""Divisão do treino de cada dobra externa em ajuste e validação (etapa 2 da tese).

Desenho (combinado em 21/12/2026, apontamento da banca): as três dobras externas da etapa 1 são
mantidas, então o teste é o mesmo em que RF, XGBoost e FairMLP foram avaliados. Dentro do treino
de cada dobra, 20% vão para a validação, onde o NSGA calcula a aptidão e registra a evolução; as
redes são treinadas nos 80% restantes (ajuste). O teste só é usado na avaliação final, com as
soluções exatamente como foram encontradas (sem retreino).

A divisão é estratificada por desfecho x subgrupo interseccional, para que todos os subgrupos
apareçam na validação nas proporções do treino, e usa semente fixa (CV_SEED): é a mesma para
todos os modelos e sementes, como as dobras externas.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

VAL_FRAC = 0.2
SPLIT_SEED = 42


def validation_split(train_idx, y, groups, frac=VAL_FRAC, seed=SPLIT_SEED):
    """Separa as posições de treino de uma dobra externa em (ajuste, validação).

    train_idx: posições (iloc) do treino da dobra externa.
    y, groups: desfecho e subgrupo interseccional da base inteira, indexados por posição.
    Estratos (desfecho x subgrupo) com menos de 2 registros no treino não podem ser divididos;
    esses registros são estratificados só pelo desfecho. Se esse estrato residual ("desfecho|outros")
    ainda tiver um único registro, ele entra no maior estrato do mesmo desfecho. Quando nenhum
    estrato residual fica com 1 registro, a divisão é idêntica à da versão anterior.
    """
    train_idx = np.asarray(train_idx)
    y_tr = pd.Series(np.asarray(y)[train_idx]).astype(str)
    g_tr = pd.Series(np.asarray(groups)[train_idx]).astype(str)
    strata = y_tr + "|" + g_tr
    counts = strata.map(strata.value_counts())
    strata = strata.where(counts >= 2, y_tr + "|outros")
    vc = strata.value_counts()
    for lone in vc.index[vc < 2]:
        y_lone = lone.split("|", 1)[0]
        same_y = vc[[s.split("|", 1)[0] == y_lone and s != lone for s in vc.index]]
        if len(same_y):
            strata = strata.replace(lone, same_y.idxmax())
    fit_pos, val_pos = train_test_split(np.arange(len(train_idx)), test_size=frac,
                                        random_state=seed, stratify=strata)
    return train_idx[np.sort(fit_pos)], train_idx[np.sort(val_pos)]
