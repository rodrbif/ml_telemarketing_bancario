# -*- coding: utf-8 -*-
"""
Comparação de algoritmos de classificação - Bank Marketing (UCI)
Alvo: y ("yes"/"no") -> o cliente aderiu ao depósito a prazo?

Algoritmos implementados do zero (Python + NumPy):
    1) Regressão Logística (gradiente descendente)
    2) Naive Bayes (Gaussiano p/ numéricas + Bernoulli p/ binárias)
    3) Árvore de Decisão (CART, critério Gini)
Cada um é comparado com o equivalente do scikit-learn em métricas e tempo.

Estrutura esperada:
    projeto/
      bank_marketing.py
      dataset/bank-full.csv      (separador ';')

Execução:
    pip install numpy pandas scikit-learn matplotlib
    python bank_marketing.py
"""



import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # salva gráficos em arquivo
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

# ==============================================================================
# 0. PARÂMETROS DO EXPERIMENTO
# ==============================================================================
CAMINHO_CSV = os.path.join("dataset", "bank-full.csv")
PASTA_SAIDA = "resultados"
SEED = 42
N_REPETICOES = 5          # nº de partições treino/teste para medir estabilidade
TAM_TESTE = 0.20          # 80% treino / 20% teste
LIMIAR = 0.5              # limiar de decisão

# Hiperparâmetros (iguais nas versões próprias e do sklearn)
LR_TAXA = 0.1
LR_EPOCAS = 1000
ARV_PROF = 6
ARV_MIN_DIV = 20
ARV_MIN_FOLHA = 10

os.makedirs(PASTA_SAIDA, exist_ok=True)

# ==============================================================================
# 1. CARGA E ANÁLISE EXPLORATÓRIA
# ==============================================================================
def carregar_dados():
    """Lê o CSV (separador ';')."""
    if not os.path.exists(CAMINHO_CSV):
        raise FileNotFoundError(f"Arquivo não encontrado: {CAMINHO_CSV}")
    return pd.read_csv(CAMINHO_CSV, sep=";")


def explorar(df):
    """Resumo rápido: tamanho, nulos, 'unknown' e balanceamento do alvo."""
    print("=" * 70, "\n1. ANÁLISE EXPLORATÓRIA\n", "=" * 70, sep="")
    print(f"Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print("Valores nulos:", int(df.isna().sum().sum()))
    print("Linhas duplicadas:", int(df.duplicated().sum()))
    unk = (df.select_dtypes("object") == "unknown").sum()
    print("\nOcorrências de 'unknown' (serão tratadas como categoria):")
    print(unk[unk > 0].to_string())
    print("\nDistribuição do alvo:")
    print((df["y"].value_counts(normalize=True) * 100).round(2).to_string())


# ==============================================================================
# 2. PRÉ-PROCESSAMENTO
# ==============================================================================
COLS_NUM = ["age", "balance", "day", "campaign", "pdays", "previous"]
COLS_YN = ["default", "housing", "loan"]
COLS_CAT = ["job", "marital", "education", "contact", "month", "poutcome"]


def preprocessar(df):
    """Limpeza, codificação e transformações (não dependem da partição,
    portanto não geram vazamento de dados)."""
    df = df.drop_duplicates().copy()

    # 'duration' só é conhecida DEPOIS da ligação -> vazamento -> remover
    df = df.drop(columns=["duration"])

    # Alvo: yes -> 1, no -> 0
    y = (df.pop("y") == "yes").astype(int).to_numpy()

    # yes/no -> 1/0
    for c in COLS_YN:
        df[c] = (df[c] == "yes").astype(int)

    # pdays = -1 significa "nunca contatado": cria indicador e zera o -1
    df["contatado_antes"] = (df["pdays"] != -1).astype(int)
    df["pdays"] = df["pdays"].clip(lower=0)

    # Variáveis assimétricas: log (balance pode ser negativo -> log assinado)
    df["balance"] = np.sign(df["balance"]) * np.log1p(df["balance"].abs())
    for c in ["campaign", "previous", "pdays"]:
        df[c] = np.log1p(df[c])

    # One-hot das categóricas ('unknown' vira uma coluna própria)
    df = pd.get_dummies(df, columns=COLS_CAT, dtype=int)

    # Numéricas primeiro, binárias depois (o Naive Bayes precisa disso)
    cols_bin = [c for c in df.columns if c not in COLS_NUM]
    df = df[COLS_NUM + cols_bin]

    print(f"\nApós pré-processamento: {df.shape[1]} atributos "
          f"({len(COLS_NUM)} numéricos + {len(cols_bin)} binários)")
    return df, y


def particionar_e_escalar(X_df, y, seed):
    """Partição estratificada + padronização (z-score) das numéricas.
    Média/desvio vêm só do TREINO (evita vazamento)."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_df, y, test_size=TAM_TESTE, stratify=y, random_state=seed)
    X_tr, X_te = X_tr.copy(), X_te.copy()
    media = X_tr[COLS_NUM].mean()
    desvio = X_tr[COLS_NUM].std().replace(0, 1)
    X_tr[COLS_NUM] = (X_tr[COLS_NUM] - media) / desvio
    X_te[COLS_NUM] = (X_te[COLS_NUM] - media) / desvio
    # Guarda o índice original de cada linha do conjunto de teste para permitir
    # identificar cada previsão salva, inclusive entre partições diferentes.
    indices_teste = X_te.index.to_numpy()
    return X_tr.to_numpy(float), X_te.to_numpy(float), y_tr, y_te, indices_teste


def pesos_balanceados(y):
    """Peso por amostra para compensar o desbalanceamento (~11% 'yes').
    Mesma fórmula do class_weight='balanced' do sklearn."""
    n, n1 = len(y), y.sum()
    return np.where(y == 1, n / (2 * n1), n / (2 * (n - n1)))


# ==============================================================================
# 3. ALGORITMOS IMPLEMENTADOS DO ZERO
# ==============================================================================

# ---------- 3.1 Regressão Logística (gradiente descendente) ----------
class RegressaoLogistica:
    """P(y=1|x) = sigmoid(w·x + b), treinada minimizando a log-loss."""

    def __init__(self, taxa=0.1, epocas=1000):
        self.taxa, self.epocas = taxa, epocas
        self.perdas = []                       # histórico p/ gráfico

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y, pesos):
        n, d = X.shape
        pesos = pesos / pesos.mean()
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.epocas):
            p = self._sigmoid(X @ self.w + self.b)
            erro = (p - y) * pesos                         # erro ponderado
            self.w -= self.taxa * (X.T @ erro) / n         # gradiente de w
            self.b -= self.taxa * erro.mean()              # gradiente de b
            self.perdas.append(-np.mean(pesos * (y * np.log(p + 1e-12)
                                                 + (1 - y) * np.log(1 - p + 1e-12))))
        return self

    def predict_proba(self, X):
        return self._sigmoid(X @ self.w + self.b)

    def predict(self, X):
        probabilidades = self.predict_proba(X)
        return (probabilidades >= LIMIAR).astype(int)


# ---------- 3.2 Naive Bayes (Gaussiano + Bernoulli) ----------
class NaiveBayes:
    """P(c|x) ∝ P(c) · Π P(x_j|c), calculado em log.
    Numéricas -> Gaussiana | Binárias -> Bernoulli (suavização de Laplace).
    Prioris iguais (0,5/0,5) = versão balanceada."""

    def __init__(self, n_num):
        self.n_num = n_num                     # nº de colunas numéricas (as primeiras)

    def fit(self, X, y):
        # As colunas numéricas devem vir antes das colunas binárias.
        Xn, Xb = X[:, :self.n_num], X[:, self.n_num:]
        # média e variância de cada atributo numérico, por classe
        self.mu = np.array([Xn[y == c].mean(axis=0) for c in (0, 1)])
        self.var = np.array([Xn[y == c].var(axis=0) for c in (0, 1)]) \
            + 1e-9 * Xn.var(axis=0).max()
        # prob. de cada atributo binário ser 1, por classe (Laplace alpha=1)
        self.theta = np.array([(Xb[y == c].sum(axis=0) + 1) / ((y == c).sum() + 2)
                               for c in (0, 1)])
        return self

    def predict_proba(self, X):
        Xn, Xb = X[:, :self.n_num], X[:, self.n_num:]
        logs = []
        for c in (0, 1):
            gauss = -0.5 * np.sum(np.log(2 * np.pi * self.var[c])
                                  + (Xn - self.mu[c]) ** 2 / self.var[c], axis=1)
            bern = (Xb * np.log(self.theta[c])
                    + (1 - Xb) * np.log(1 - self.theta[c])).sum(axis=1)
            logs.append(gauss + bern)          # prioris iguais -> não influenciam
        logs = np.column_stack(logs)
        logs -= logs.max(axis=1, keepdims=True)    # estabilidade numérica
        p = np.exp(logs)
        return (p / p.sum(axis=1, keepdims=True))[:, 1]


# ---------- 3.3 Árvore de Decisão CART (Gini) ----------
class ArvoreCART:
    """Árvore binária. Em cada nó escolhe (atributo, limiar) que minimiza a
    impureza de Gini ponderada dos filhos. Gini = 2·p·(1-p) no caso binário.
    Cada nó é um dict: folha {'proba'} ou interno {'j','lim','esq','dir'}."""

    def __init__(self, max_prof=6, min_div=20, min_folha=10):
        self.max_prof, self.min_div, self.min_folha = max_prof, min_div, min_folha

    def fit(self, X, y, pesos):
        self.arvore = self._construir(X, y, pesos, 0)
        return self

    def _melhor_divisao(self, X, y, w):
        """Testa todos os atributos e limiares; devolve o melhor corte."""
        n, W = len(y), w.sum()
        p_pai = (w * y).sum() / W
        melhor = (None, None, 2 * p_pai * (1 - p_pai))     # (atributo, limiar, gini)
        qtd_esq = np.arange(1, n)                          # nº de amostras à esquerda

        for j in range(X.shape[1]):
            ordem = np.argsort(X[:, j], kind="stable")
            xs, ws, ys = X[ordem, j], w[ordem], y[ordem]
            # pesos acumulados à esquerda de cada corte possível
            wl = np.cumsum(ws)[:-1]
            wpl = np.cumsum(ws * ys)[:-1]
            wr, wpr = W - wl, (w * y).sum() - wpl
            # corte válido: valores diferentes e tamanho mínimo das folhas
            ok = (xs[:-1] < xs[1:]) & (qtd_esq >= self.min_folha) \
                & (n - qtd_esq >= self.min_folha)
            if not ok.any():
                continue
            pl, pr = wpl / wl, wpr / wr
            gini = (wl * 2 * pl * (1 - pl) + wr * 2 * pr * (1 - pr)) / W
            gini = np.where(ok, gini, np.inf)
            i = int(np.argmin(gini))
            if gini[i] < melhor[2] - 1e-12:
                melhor = (j, (xs[i] + xs[i + 1]) / 2, gini[i])
        return melhor[0], melhor[1]

    def _construir(self, X, y, w, prof):
        proba = (w * y).sum() / w.sum()                    # P(y=1) ponderada
        folha = {"proba": proba}
        # critérios de parada
        if prof >= self.max_prof or len(y) < self.min_div or proba in (0.0, 1.0):
            return folha
        j, lim = self._melhor_divisao(X, y, w)
        if j is None:                                      # nenhum corte melhora
            return folha
        m = X[:, j] <= lim
        return {"j": j, "lim": lim,
                "esq": self._construir(X[m], y[m], w[m], prof + 1),
                "dir": self._construir(X[~m], y[~m], w[~m], prof + 1)}

    def predict_proba(self, X):
        return np.array([self._prever(self.arvore, x) for x in X])

    def _prever(self, no, x):
        while "proba" not in no:                           # desce até uma folha
            no = no["esq"] if x[no["j"]] <= no["lim"] else no["dir"]
        return no["proba"]


# ==============================================================================
# 4. EQUIVALENTES DO SCIKIT-LEARN
# ==============================================================================
class SklearnNB:
    """GaussianNB (numéricas) + BernoulliNB (binárias), somando log-verossimilhanças.
    Prioris iguais (balanceado), como na versão própria."""

    def __init__(self, n_num):
        self.n_num = n_num
        self.g = GaussianNB(priors=[0.5, 0.5])
        self.b = BernoulliNB(alpha=1.0, binarize=None, class_prior=[0.5, 0.5])

    def fit(self, X, y):
        self.g.fit(X[:, :self.n_num], y)
        self.b.fit(X[:, self.n_num:], y)
        return self

    def predict_proba(self, X):
        logs = (self.g.predict_joint_log_proba(X[:, :self.n_num])
                + self.b.predict_joint_log_proba(X[:, self.n_num:]))
        logs -= logs.max(axis=1, keepdims=True)
        p = np.exp(logs)
        return (p / p.sum(axis=1, keepdims=True))[:, 1]


class SklearnWrapper:
    """Padroniza a interface: fit(X, y) e predict_proba(X) -> P(y=1)."""

    def __init__(self, modelo):
        self.modelo = modelo

    def fit(self, X, y):
        self.modelo.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.modelo.predict_proba(X)[:, 1]


def criar_modelos(n_num):
    """{nome: (modelo, usa_pesos)} - pares próprio x sklearn."""
    return {
        "RegLog (própria)": (RegressaoLogistica(LR_TAXA, LR_EPOCAS), True),
        "RegLog (sklearn)": (SklearnWrapper(LogisticRegression(
            penalty=None, class_weight="balanced", max_iter=2000)), False),
        "NaiveBayes (própria)": (NaiveBayes(n_num), False),
        "NaiveBayes (sklearn)": (SklearnNB(n_num), False),
        "Árvore (própria)": (ArvoreCART(ARV_PROF, ARV_MIN_DIV, ARV_MIN_FOLHA), True),
        "Árvore (sklearn)": (SklearnWrapper(DecisionTreeClassifier(
            max_depth=ARV_PROF, min_samples_split=ARV_MIN_DIV,
            min_samples_leaf=ARV_MIN_FOLHA, class_weight="balanced",
            random_state=0)), False),
    }


# ==============================================================================
# 5. MÉTRICAS (calculadas manualmente a partir da matriz de confusão)
# ==============================================================================
def metricas(y_real, proba):
    pred = (proba >= LIMIAR).astype(int)
    vp = np.sum((y_real == 1) & (pred == 1))
    vn = np.sum((y_real == 0) & (pred == 0))
    fp = np.sum((y_real == 0) & (pred == 1))
    fn = np.sum((y_real == 1) & (pred == 0))
    prec = vp / (vp + fp) if vp + fp else 0.0
    rec = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"Acurácia": (vp + vn) / len(y_real), "Precisão": prec,
            "Recall": rec, "F1-Score": f1,
            "ROC-AUC": roc_auc_score(y_real, proba)}


# ==============================================================================
# 6. EXPERIMENTO: treina, mede tempos e avalia em uma partição
# ==============================================================================
def rodar_experimento(X_df, y, seed):
    """Treina e avalia os modelos em uma partição.

    Retorna:
      - métricas e tempos agregados por modelo;
      - probabilidades individuais para cada observação do conjunto de teste.
    """
    X_tr, X_te, y_tr, y_te, indices_teste = particionar_e_escalar(X_df, y, seed)
    pesos = pesos_balanceados(y_tr)
    linhas = []
    previsoes = []

    for nome, (modelo, usa_pesos) in criar_modelos(len(COLS_NUM)).items():
        t0 = time.perf_counter()                           # --- tempo de treino
        modelo.fit(X_tr, y_tr, pesos) if usa_pesos else modelo.fit(X_tr, y_tr)
        t_treino = time.perf_counter() - t0

        t0 = time.perf_counter()                           # --- tempo de inferência
        proba = modelo.predict_proba(X_te)
        t_infer = time.perf_counter() - t0

        m = metricas(y_te, proba)
        m.update({"Modelo": nome, "Treino (s)": t_treino, "Inferência (s)": t_infer})
        linhas.append(m)

        # Uma linha por observação e modelo. A coluna ID_linha_original permite
        # rastrear a observação no CSV original, após a remoção de duplicatas.
        previsoes_modelo = pd.DataFrame({
            "Repeticao": seed,
            "ID_linha_original": indices_teste,
            "Modelo": nome,
            "y_real": np.asarray(y_te, dtype=int),
            "probabilidade_y_1": np.asarray(proba, dtype=float),
            "classe_prevista": (np.asarray(proba) >= LIMIAR).astype(int),
            "limiar": LIMIAR,
        })
        previsoes.append(previsoes_modelo)

    metricas_particao = pd.DataFrame(linhas).set_index("Modelo")
    previsoes_particao = pd.concat(previsoes, ignore_index=True)
    return metricas_particao, previsoes_particao


# ==============================================================================
# 7. PROGRAMA PRINCIPAL
# ==============================================================================
def main():
    pd.set_option("display.width", 200)

    df = carregar_dados()
    explorar(df)

    print("\n" + "=" * 70 + "\n2. PRÉ-PROCESSAMENTO\n" + "=" * 70)
    X_df, y = preprocessar(df)

    # Repete o experimento em várias partições (mede estabilidade)
    print("\n" + "=" * 70 + f"\n3. TREINO E AVALIAÇÃO ({N_REPETICOES} partições)\n" + "=" * 70)
    resultados = []
    previsoes_todas_particoes = []
    for k in range(N_REPETICOES):
        metricas_particao, previsoes_particao = rodar_experimento(X_df, y, SEED + k)
        resultados.append(metricas_particao)
        previsoes_todas_particoes.append(previsoes_particao)
        print(f"  partição {k + 1}/{N_REPETICOES} concluída")

    todos = pd.concat(resultados)
    previsoes_individuais = pd.concat(previsoes_todas_particoes, ignore_index=True)

    cols_metricas = ["Acurácia", "Precisão", "Recall", "F1-Score", "ROC-AUC"]
    cols_tempo = ["Treino (s)", "Inferência (s)"]
    ordem = resultados[0].index                            # mantém ordem dos modelos
    media = todos.groupby(level=0).mean().loc[ordem]
    desvio = todos.groupby(level=0).std().loc[ordem]

    print("\n>>> MÉDIA DAS MÉTRICAS")
    print(media[cols_metricas].to_string())
    print("\n>>> DESVIO-PADRÃO (estabilidade)")
    print(desvio[cols_metricas].to_string())
    print("\n>>> CUSTO COMPUTACIONAL (média, em segundos)")
    print(media[cols_tempo].to_string())

    # ------------------------------------------------------------------
    # 8. COMPARAÇÃO FINAL: própria x sklearn
    # ------------------------------------------------------------------
    print("\n" + "=" * 70 + "\n4. COMPARAÇÃO FINAL: PRÓPRIA x SKLEARN\n" + "=" * 70)
    linhas = []
    for alg in ["RegLog", "NaiveBayes", "Árvore"]:
        p, s = media.loc[f"{alg} (própria)"], media.loc[f"{alg} (sklearn)"]
        linha = {"Algoritmo": alg}
        for c in cols_metricas:
            linha[f"Δ {c}"] = p[c] - s[c]                  # própria - sklearn
        linha["Treino próprio/sklearn (x)"] = p["Treino (s)"] / s["Treino (s)"]
        linha["Inferência próprio/sklearn (x)"] = p["Inferência (s)"] / s["Inferência (s)"]
        linhas.append(linha)
    comp = pd.DataFrame(linhas).set_index("Algoritmo")
    print("Δ = métrica da implementação própria menos a do sklearn")
    print("(x) = quantas vezes a implementação própria é mais lenta (>1) ou rápida (<1)\n")
    print(comp.round(4).to_string())

    # Conclusão automática em texto
    print("\n>>> LEITURA DOS RESULTADOS")
    for alg, r in comp.iterrows():
        dif_f1 = abs(r["Δ F1-Score"])
        qualidade = "equivalente" if dif_f1 < 0.01 else "diferente"
        print(f"  - {alg}: qualidade {qualidade} (|ΔF1| = {dif_f1:.4f}); "
              f"treino {r['Treino próprio/sklearn (x)']:.1f}x e "
              f"inferência {r['Inferência próprio/sklearn (x)']:.1f}x o tempo do sklearn.")

    # ------------------------------------------------------------------
    # 9. SALVA TABELAS E GRÁFICOS
    # ------------------------------------------------------------------
    media.to_csv(os.path.join(PASTA_SAIDA, "metricas_media.csv"))
    desvio.to_csv(os.path.join(PASTA_SAIDA, "metricas_desvio.csv"))
    comp.to_csv(os.path.join(PASTA_SAIDA, "comparacao_propria_vs_sklearn.csv"))

    # Salva as probabilidades individuais em formato longo: uma linha por
    # observação, partição e modelo. Inclui y_real e classe prevista.
    caminho_prob_long = os.path.join(PASTA_SAIDA, "probabilidades_individuais.csv")
    previsoes_individuais.to_csv(caminho_prob_long, index=False, float_format="%.12g")

    # Também salva uma versão larga, com uma coluna de probabilidade por modelo,
    # facilitando comparar diretamente as versões própria e scikit-learn.
    chaves = ["Repeticao", "ID_linha_original", "y_real"]
    probabilidades_largas = previsoes_individuais.pivot(
        index=chaves,
        columns="Modelo",
        values="probabilidade_y_1",
    ).reset_index()
    probabilidades_largas.columns.name = None
    caminho_prob_wide = os.path.join(PASTA_SAIDA, "probabilidades_comparacao.csv")
    probabilidades_largas.to_csv(caminho_prob_wide, index=False, float_format="%.12g")

    print(f"\nProbabilidades individuais salvas em: '{caminho_prob_long}'")
    print(f"Probabilidades lado a lado salvas em: '{caminho_prob_wide}'")

    # Gráfico 1: métricas
    media[cols_metricas].plot(kind="bar", figsize=(11, 5), width=0.85,
                              yerr=desvio[cols_metricas], capsize=2)
    plt.title("Métricas médias no teste (barras = desvio-padrão)")
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.legend(loc="lower right", ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_SAIDA, "comparacao_metricas.png"), dpi=130)
    plt.close()

    # Gráfico 2: tempos (escala log, pois as diferenças são grandes)
    media[cols_tempo].plot(kind="bar", figsize=(10, 4.5), width=0.8, logy=True)
    plt.title("Custo computacional médio (escala log)")
    plt.ylabel("Segundos")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_SAIDA, "comparacao_tempos.png"), dpi=130)
    plt.close()

    print(f"\nConcluído. Métricas, gráficos e probabilidades individuais salvos em '{PASTA_SAIDA}/'.")


if __name__ == "__main__":
    main()