"""
baselines.py — Métodos de mitigação de referência (fase B do benchmark)
=======================================================================

Concorrentes da rede adversarial com λ por cabeça otimizado pelo NSGA-II, um por família:

  pré-processamento   kamiran_calders_weights      Kamiran & Calders (2012), reponderação
  durante o treino    ZhangAdversarialClassifier   Zhang, Lemoine & Mitchell (2018)
                      GerryFairClassifier          Kearns, Neel, Roth & Wu (2018), FairFictPlay
  pós-processamento   fit_threshold_optimizer      Hardt, Price & Srebro (2016), via Fairlearn

Em todos, a restrição é definida sobre o subgrupo interseccional, e os atributos protegidos não
entram como variáveis de entrada do classificador. Exceção inerente ao método: o pós-processamento
de Hardt usa o subgrupo na decisão (limiar por grupo).

GerryFair: implementação própria e vetorizada do FairFictPlay, seguindo a estrutura da do AIF360
0.6.1 (aif360.algorithms.inprocessing.gerryfair), com três diferenças:
  1. o AIF360 zera o índice do subgrupo dentro do laço de atualização de custos
     (auditor.update_costs: `X_prime_0_index = 0` dentro do `for`), de modo que todo exemplo recebe
     a pertinência do primeiro; aqui cada exemplo usa a própria pertinência;
  2. a taxa do grupo "negativo" usa os membros desse grupo (o AIF360 usa o complemento do grupo
     positivo);
  3. o aprendiz não recebe os atributos protegidos (no AIF360 eles fazem parte de X); o auditor
     continua definindo subgrupos sobre eles.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y
from torch.utils.data import DataLoader, TensorDataset

from utils.fair_networks import FairMLPModel


# ---------------------------------------------------------------------------
# Kamiran & Calders (2012): reponderação
# ---------------------------------------------------------------------------

def kamiran_calders_weights(y, groups):
    """Peso w(g, y) = P(g) P(y) / P(g, y), estimado no conjunto de treino.

    Torna desfecho e subgrupo independentes na distribuição ponderada. Combinações (g, y) ausentes
    não ocorrem no treino e por isso não precisam de peso.
    """
    df = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y)})
    n = len(df)
    p_g = df["g"].map(df["g"].value_counts() / n)
    p_y = df["y"].map(df["y"].value_counts() / n)
    p_gy = df.groupby(["g", "y"])["y"].transform("size") / n
    return (p_g * p_y / p_gy).to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Hardt, Price & Srebro (2016): pós-processamento por limiar de grupo
# ---------------------------------------------------------------------------

OTHER_GROUP = "__outros__"


def merge_small_groups(groups, y, min_n=30):
    """Subgrupos com menos de min_n casos ou sem uma das classes viram um grupo único.

    O ThresholdOptimizer precisa das duas classes em cada grupo para estimar TPR e FPR. Devolve a
    série recodificada e o conjunto de grupos mantidos (para recodificar o teste da mesma forma).
    """
    g = pd.Series(np.asarray(groups, dtype=object))
    yy = pd.Series(np.asarray(y))
    stats = yy.groupby(g).agg(["size", "nunique"])
    keep = set(stats.index[(stats["size"] >= min_n) & (stats["nunique"] == 2)])
    return recode_groups(g, keep), keep


def recode_groups(groups, keep):
    g = pd.Series(np.asarray(groups, dtype=object))
    return g.where(g.isin(keep), OTHER_GROUP).to_numpy()


class _Float64Proba(BaseEstimator, ClassifierMixin):
    """Repassa um estimador já treinado devolvendo probabilidades em float64.

    O XGBoost devolve float32, e o ThresholdOptimizer do Fairlearn 0.15 falha com pandas 3 ao
    gravar esses valores numa série float32 (TypeError "Invalid value ... for dtype float32").
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.asarray(self.estimator.predict_proba(X), dtype=np.float64)

    def predict(self, X):
        return self.estimator.predict(X)

    @property
    def classes_(self):
        return self.estimator.classes_

    def __sklearn_is_fitted__(self):
        return True


def fit_threshold_optimizer(estimator, X_val, y_val, groups_val, objective="accuracy_score",
                            constraints="equalized_odds", min_n=30):
    """Ajusta o pós-processamento de Hardt sobre um estimador já treinado, na validação."""
    from fairlearn.postprocessing import ThresholdOptimizer
    g_val, keep = merge_small_groups(groups_val, y_val, min_n=min_n)
    opt = ThresholdOptimizer(estimator=_Float64Proba(estimator), constraints=constraints, objective=objective,
                             prefit=True, predict_method="predict_proba")
    opt.fit(X_val, np.asarray(y_val), sensitive_features=g_val)
    return opt, keep


# ---------------------------------------------------------------------------
# Zhang, Lemoine & Mitchell (2018): debiasing adversarial com projeção do gradiente
# ---------------------------------------------------------------------------

class _ZhangAdversary(nn.Module):
    """Adversário de Zhang et al. (2018), versão para equalized odds.

    Entrada: s = sigmoid((1 + |c|) * logit) e, como o adversário conhece o rótulo verdadeiro,
    s*y e s*(1-y). Saída: logits do subgrupo interseccional (softmax sobre os grupos).
    """

    def __init__(self, n_groups):
        super().__init__()
        self.c = nn.Parameter(torch.ones(1))
        self.out = nn.Linear(3, n_groups)

    def forward(self, logit, y):
        s = torch.sigmoid((1 + self.c.abs()) * logit)
        return self.out(torch.stack([s, s * y, s * (1 - y)], dim=1))


class ZhangAdversarialClassifier(BaseEstimator, ClassifierMixin):
    """Preditor MLP (mesma arquitetura da FairMLP) com o adversário de Zhang et al. (2018).

    Atualização do preditor: grad L_P - proj_{grad L_A}(grad L_P) - alpha * grad L_A, por tensor de
    parâmetros, como na implementação de referência do AIF360. O adversário prevê o subgrupo
    interseccional a partir da saída do preditor e do rótulo (equalized odds). Os atributos
    protegidos são as ÚLTIMAS colunas de X (codificação ordinal) e não entram no preditor.
    """

    def __init__(self, hidden_dims=(128, 64), lr=0.001, epochs=15, batch_size=256, alpha=1.0,
                 num_sensitive_attrs=2, sensitive_dims_list=None, random_state=42):
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.num_sensitive_attrs = num_sensitive_attrs
        self.sensitive_dims_list = sensitive_dims_list
        self.random_state = random_state

    def _split(self, X):
        k = X.shape[1] - self.num_sensitive_attrs
        return np.asarray(X[:, :k], dtype=np.float32), np.asarray(X[:, k:], dtype=np.int64)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = unique_labels(y)
        X_feat, X_sens = self._split(X)
        _, group_idx = np.unique(X_sens, axis=0, return_inverse=True)
        n_groups = int(group_idx.max()) + 1

        torch.manual_seed(self.random_state)
        self.model_ = FairMLPModel(input_dim=X_feat.shape[1], hidden_dims=list(self.hidden_dims))
        adversary = _ZhangAdversary(n_groups)
        opt_p = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        opt_a = torch.optim.Adam(adversary.parameters(), lr=self.lr)
        params_p = [p for p in self.model_.parameters() if p.requires_grad]

        loader = DataLoader(TensorDataset(torch.from_numpy(X_feat),
                                          torch.tensor(np.asarray(y, dtype=np.float32)),
                                          torch.from_numpy(group_idx.astype(np.int64))),
                            batch_size=self.batch_size, shuffle=True)
        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb, gb in loader:
                logit = self.model_(xb)
                loss_p = F.binary_cross_entropy_with_logits(logit, yb)
                loss_a = F.cross_entropy(adversary(logit, yb), gb)

                grads_p = torch.autograd.grad(loss_p, params_p, retain_graph=True)
                grads_a = torch.autograd.grad(loss_a, params_p, retain_graph=True)
                for p, gp, ga in zip(params_p, grads_p, grads_a):
                    unit = ga / (ga.norm() + 1e-8)
                    p.grad = gp - (gp * unit).sum() * unit - self.alpha * ga
                opt_p.step()

                # Adversário: minimiza a própria perda com a saída do preditor congelada.
                opt_a.zero_grad()
                F.cross_entropy(adversary(logit.detach(), yb), gb).backward()
                opt_a.step()
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X_feat, _ = self._split(check_array(X, dtype=None))
        self.model_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.model_(torch.from_numpy(X_feat))).numpy()
        return np.vstack([1 - p, p]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Kearns, Neel, Roth & Wu (2018): GerryFair / FairFictPlay
# ---------------------------------------------------------------------------

class GerryFairClassifier:
    """FairFictPlay vetorizado (ver o cabeçalho do módulo para as diferenças em relação ao AIF360).

    fairness_def: "FP" (taxa de falso positivo) ou "FN" (falso negativo), em relação a y = 1.
    Na tese y = 1 é o desfecho favorável, então "FN" iguala a taxa com que casos que mereciam o
    desfecho favorável são negados (análogo de igualdade de oportunidade).
    O auditor busca subgrupos definidos por funções lineares dos atributos protegidos (one-hot),
    o que inclui as interseções.
    """

    def __init__(self, C=10.0, gamma=0.01, max_iters=50, fairness_def="FN",
                 predictor=None, early_termination=True):
        self.C = C
        self.gamma = gamma
        self.max_iters = max_iters
        self.fairness_def = fairness_def
        self.predictor = predictor if predictor is not None else LinearRegression()
        self.early_termination = early_termination

    @staticmethod
    def _members(X_prime, costs):
        """Melhor grupo para o custo dado: membros = regressão linear do custo < 0."""
        reg = LinearRegression().fit(X_prime, costs)
        return (reg.predict(X_prime) < 0).astype(int)

    def fit(self, X, y, X_prime):
        if self.fairness_def not in ("FP", "FN"):
            raise ValueError("fairness_def deve ser 'FP' ou 'FN'")
        X = np.asarray(X, dtype=np.float64)
        X_prime = np.asarray(X_prime, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        fp = self.fairness_def == "FP"
        audit_y = y if fp else 1 - y
        mask0 = audit_y == 0                       # exemplos em que a taxa é medida
        Xp0 = X_prime[mask0]
        m = int(mask0.sum())

        c0 = np.zeros(n) if fp else (2 * y - 1) / n
        c1 = -(2 * y - 1) / n if fp else np.zeros(n)
        preds = np.zeros(n)
        self.classifiers_, self.errors_, self.violations_ = [], [], []

        for t in range(1, self.max_iters):
            # Aprendiz: melhor resposta ao problema de classificação sensível a custo.
            reg0 = clone(self.predictor).fit(X, c0)
            reg1 = clone(self.predictor).fit(X, c1)
            self.classifiers_.append((reg0, reg1))
            h = (reg1.predict(X) < reg0.predict(X)).astype(float)
            preds = (t - 1) / t * preds + h / t
            self.errors_.append(float(np.mean(np.abs(preds - y))))

            # Auditor: subgrupo com maior violação ponderada.
            rate = preds[mask0] if fp else 1 - preds[mask0]
            base = rate.mean()
            best = None
            for direction, costs in ((1, -(base - rate) / n), (-1, -(rate - base) / n)):
                g = self._members(Xp0, costs)
                g_rate = rate[g == 1].mean() if g.any() else 0.0
                w_disp = abs(g_rate - base) * g.sum() / n
                if best is None or w_disp > best[0]:
                    best = (w_disp, direction, g)
            w_disp, direction, g = best
            self.violations_.append(float(w_disp))

            # Atualização dos custos (cada exemplo com a própria pertinência ao grupo).
            new = (1.0 / n) * direction * self.C * (1.0 / t) * (g.sum() / m - g)
            if abs(w_disp) < self.gamma:
                new = np.zeros(m)
            if fp:
                c1[mask0] = (c1[mask0] - 1.0 / n) * ((t - 1.0) / t) + new + 1.0 / n
                c1[~mask0] = -1.0 / n
            else:
                c0[mask0] = (c0[mask0] - 1.0 / n) * ((t - 1.0) / t) + new + 1.0 / n
                c0[~mask0] = -1.0 / n

            if (self.early_termination and len(self.errors_) >= 5
                    and (self.errors_[-1] == self.errors_[-2]
                         or self.violations_[-1] == self.violations_[-2])
                    and self.violations_[-1] < self.gamma):
                break
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        p = np.mean([(r1.predict(X) < r0.predict(X)).astype(float)
                     for r0, r1 in self.classifiers_], axis=0)
        return np.vstack([1 - p, p]).T

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
