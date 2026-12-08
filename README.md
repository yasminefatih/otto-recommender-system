<div align="center">

# OTTO – Système de recommandation multi-objectif

**Prédire les clics, les ajouts au panier et les commandes d'un client e-commerce à partir de sa session en cours**

[![Kaggle](https://img.shields.io/badge/Kaggle-OTTO%20Recommender%20System-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/otto-recommender-system)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-DataFrames-CD792C?logo=polars&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaRank-9ACD32)
![XGBoost](https://img.shields.io/badge/XGBoost-rank%3Apairwise-EB5B2A)
![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-4B8BBE)

**Score Private final : 0,59212** · environ 98 % du score de la 3ᵉ place (0,60382)

<img src="docs/figures/graphical_abstract.svg" alt="Graphical abstract de la solution OTTO" width="100%">

</div>

---

## Sommaire

1. [Le problème](#1-le-problème)
2. [Architecture de la solution](#2-architecture-de-la-solution)
3. [Approche globale](#3-approche-globale)
4. [Résultats](#4-résultats)
5. [Structure du dépôt](#5-structure-du-dépôt)
6. [Reproduire les résultats](#6-reproduire-les-résultats)
7. [Enseignements](#7-enseignements)
8. [Références](#8-références)

---

## 1. Le problème

La compétition Kaggle *OTTO – Multi-Objective Recommender System* demande, pour chaque session d'achat tronquée, de proposer **20 produits** pour trois objectifs :

| Objectif | Ce qu'il faut prédire | Poids |
|---|---|:---:|
| `clicks` | le prochain produit cliqué | 10 % |
| `carts` | les produits ajoutés au panier | 30 % |
| `orders` | les produits commandés | **60 %** |

```text
Score = 0,10 × Recall@20(clicks) + 0,30 × Recall@20(carts) + 0,60 × Recall@20(orders)
```

| Données | Train | Test |
|---|---|---|
| Période | 4 semaines (juillet–août 2022) | la semaine suivante |
| Sessions | 12 899 779 | 1 671 803 |
| Événements | 216 716 096 | 6 928 123 |
| Produits distincts | 1 855 603 | — |

Constats de l'analyse exploratoire : sessions de test très courtes (médiane de 2 événements), **59,6 %** des commandes portent sur des produits déjà vus dans la session, mais environ **68 %** des clics portent sur des produits nouveaux.

---

## 2. Architecture de la solution

La solution suit l'architecture **à deux étages** (*candidate generation + learning to rank*) utilisée par les meilleures équipes de la compétition.

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Georgia, 'Noto Serif', serif","primaryColor":"#EEF2F8","primaryBorderColor":"#1E3A5F","primaryTextColor":"#0F1E33","lineColor":"#475569","clusterBkg":"#F8FAFC","clusterBorder":"#94A3B8"}}}%%
flowchart TB
    subgraph D["① Données OTTO"]
        direction LR
        TR[("Sessions d'entraînement<br/>12,9 M sessions · 216 M événements")]
        TE[("Sessions de test tronquées<br/>1,67 M sessions")]
    end

    subgraph P["② Pré-calculs hors ligne · une seule fois"]
        direction LR
        CV["<b>Co-visitation</b><br/>clicks · carts-orders · buy2buy<br/>top 40 voisins"]
        W2V["<b>Word2Vec (CBOW)</b><br/>1 vecteur de 32 dim.<br/>par produit"]
        ST["<b>Statistiques produits</b><br/>popularité · conversion<br/>tendance 7 jours"]
    end

    subgraph S["③ Pipeline à deux étages · par session"]
        direction LR
        CG["<b>Génération de candidats</b><br/>historique ∪ voisins<br/>1,86 M → ~100–250"]
        FE["<b>Ingénierie des features</b><br/>51 features par<br/>(session, produit)"]
        LGB["<b>LightGBM</b><br/>LambdaRank"]
        XGB["<b>XGBoost</b><br/>rank:pairwise"]
        ENS(("Ensemble<br/>pondéré"))
        CG --> FE
        FE --> LGB
        FE --> XGB
        LGB --> ENS
        XGB --> ENS
    end

    subgraph O["④ Sorties évaluées par Recall@20"]
        direction LR
        OC["Top 20 clics<br/>poids 0,10"]
        OK["Top 20 paniers<br/>poids 0,30"]
        OO["<b>Top 20 commandes</b><br/>poids 0,60"]
    end

    TR ~~~ TE
    CV ~~~ W2V ~~~ ST
    OC ~~~ OK ~~~ OO
    D ==> P
    P ==> S
    S ==> O

    classDef data fill:#F1F5F9,stroke:#64748B,color:#0F1E33
    classDef pre fill:#E6F4EF,stroke:#0F766E,color:#0F3D36
    classDef stage fill:#E8EEF8,stroke:#1E3A5F,color:#0F1E33
    classDef model fill:#1E3A5F,stroke:#1E3A5F,color:#FFFFFF
    classDef out fill:#FFFFFF,stroke:#1E3A5F,color:#0F1E33
    class TR,TE data
    class CV,W2V,ST pre
    class CG,FE stage
    class LGB,XGB,ENS,OO model
    class OC,OK out
```

<sub>Figure 1 — Architecture générale. Les pré-calculs sont appris une seule fois ; le pipeline à deux étages est appliqué à chaque session.</sub>

| Étage | Rôle | Détail |
|---|---|---|
| **Pré-calculs** | appris une seule fois sur les 4 semaines de données | 3 matrices de co-visitation (top 40 voisins), embeddings Word2Vec (32 dim.), statistiques produits |
| **Génération de candidats** | réduire 1,86 M produits à ~100–250 par session | historique + voisins de co-visitation + voisins des 3 derniers produits vus |
| **Features** | décrire chaque couple (session, produit) | 51 features : récence, co-visitation, rangs, popularité, tendance, session, Word2Vec |
| **Learning to rank** | classer les candidats | LightGBM `lambdarank` + XGBoost `rank:pairwise`, ensemble pondéré, **un modèle par objectif** |

### 2.1 Génération des produits candidats

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Georgia, 'Noto Serif', serif","primaryColor":"#EEF2F8","primaryBorderColor":"#1E3A5F","primaryTextColor":"#0F1E33","lineColor":"#475569","clusterBkg":"#F8FAFC","clusterBorder":"#94A3B8"}}}%%
flowchart LR
    S(["Session de test"]) --> H["Historique<br/>produits vus"]
    S --> B["Produits mis au panier<br/>ou commandés"]
    S --> R["3 derniers<br/>produits vus"]

    H -->|"matrice clicks"| N1["Top 80 voisins"]
    H -->|"matrice carts-orders"| N2["Top 80 voisins"]
    B -->|"matrice buy2buy"| N3["Top 40 voisins"]
    R -->|"clicks + carts-orders"| N4["Top 40 voisins"]

    H --> U{{"Union<br/>sans doublon"}}
    N1 --> U
    N2 --> U
    N3 --> U
    N4 --> U
    U --> C[("Produits candidats<br/>Recall MAX = 0,644")]

    classDef data fill:#F1F5F9,stroke:#64748B,color:#0F1E33
    classDef stage fill:#E8EEF8,stroke:#1E3A5F,color:#0F1E33
    classDef pre fill:#E6F4EF,stroke:#0F766E,color:#0F3D36
    classDef key fill:#1E3A5F,stroke:#1E3A5F,color:#FFFFFF
    class S,H,B,R data
    class N1,N2,N3,N4 pre
    class U stage
    class C key
```

<sub>Figure 2 — Sources de candidats. Le Recall MAX mesure le score qu'obtiendrait un classement parfait de ces candidats.</sub>

### 2.2 Apprentissage du classement

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Georgia, 'Noto Serif', serif","primaryColor":"#EEF2F8","primaryBorderColor":"#1E3A5F","primaryTextColor":"#0F1E33","lineColor":"#475569","clusterBkg":"#F8FAFC","clusterBorder":"#94A3B8"}}}%%
flowchart TB
    C["<b>Candidats + 51 features</b><br/>1 ligne par (session, produit)"]
    C --> LB["<b>Labels</b><br/>1 si le produit apparaît dans la suite de la session"]
    LB --> NS["<b>Échantillonnage</b><br/>sessions avec ≥ 1 positif · 10 % des négatifs"]
    NS --> G["<b>Groupement par session</b><br/>paramètre group"]

    G --> M1["<b>Ranker clics</b><br/>LightGBM + XGBoost"]
    G --> M2["<b>Ranker paniers</b><br/>LightGBM + XGBoost"]
    G --> M3["<b>Ranker commandes</b><br/>LightGBM + XGBoost"]

    M1 --> Z["<b>Ensemble</b><br/>w · LightGBM + (1 − w) · XGBoost<br/>scores standardisés, w choisi par objectif"]
    M2 --> Z
    M3 --> Z
    Z --> T["<b>Tri par score</b><br/>top 20 produits par session et par objectif"]

    classDef stage fill:#E8EEF8,stroke:#1E3A5F,color:#0F1E33
    classDef model fill:#1E3A5F,stroke:#1E3A5F,color:#FFFFFF
    classDef out fill:#FFFFFF,stroke:#1E3A5F,color:#0F1E33
    class C,LB,NS,G stage
    class M1,M2,M3 model
    class Z,T out
```

<sub>Figure 3 — Entraînement et prédiction des trois rankers (un par objectif).</sub>

### 2.3 Validation locale

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Georgia, 'Noto Serif', serif","primaryColor":"#EEF2F8","primaryBorderColor":"#1E3A5F","primaryTextColor":"#0F1E33","lineColor":"#475569","clusterBkg":"#F8FAFC","clusterBorder":"#94A3B8"}}}%%
flowchart LR
    W1["<b>Semaines 1 à 3</b><br/>sessions complètes"] --> PC["<b>Co-visitation<br/>+ Word2Vec</b><br/>version validation"]
    W4["<b>Semaine 4</b><br/>sessions tronquées<br/>+ suite connue (labels)"] --> SP{"Tirage<br/>aléatoire<br/>des sessions"}
    PC --> SP
    SP -->|"1 000 000 sessions"| TRN["<b>Entraînement</b><br/>des rankers<br/>labels 0 / 1"]
    SP -->|"200 000 sessions"| EVA["<b>Évaluation</b><br/>sessions jamais vues<br/>Recall@20"]

    classDef data fill:#F1F5F9,stroke:#64748B,color:#0F1E33
    classDef pre fill:#E6F4EF,stroke:#0F766E,color:#0F3D36
    classDef stage fill:#E8EEF8,stroke:#1E3A5F,color:#0F1E33
    classDef key fill:#1E3A5F,stroke:#1E3A5F,color:#FFFFFF
    class W1,W4 data
    class PC pre
    class SP,TRN stage
    class EVA key
```

<sub>Figure 4 — Le découpage officiel est reproduit en local ; les 200 000 sessions d'évaluation sont les mêmes pour toutes les versions. Écart local → Kaggle stable (+0,006 à +0,010).</sub>

---

## 3. Approche globale

Cinq versions successives, chacune mesurée avant d'être soumise. Chaque étape corrige une limite de la précédente :

| # | Version | Limite corrigée | Idée |
|:-:|---|---|---|
| 1 | Baseline | — | historique de la session + produits populaires |
| 2 | Co-visitation | la baseline ne trouve que des produits déjà vus | 3 matrices de produits consultés ensemble |
| 3 | Ranker v1 | le tri suit des règles fixées à la main | candidats + 30 features + LightGBM LambdaRank |
| 4 | Ranker v2+v3 | le ranker est plafonné par ses candidats | 40 voisins, 3 derniers produits, popularité et tendance |
| 5 | Ranker v4 | les features ne mesurent pas la similarité entre produits | Word2Vec + ensemble LightGBM / XGBoost |

---

## 4. Résultats

| # | Version | Score local | **Private** | Public |
|:-:|---|:-:|:-:|:-:|
| 1 | Baseline | 0,4831 | 0,48933 | 0,48797 |
| 2 | Co-visitation | 0,5569 | 0,56713 | 0,56728 |
| 3 | Ranker v1 | 0,5743 | 0,58060 | 0,58054 |
| 4 | Ranker v2+v3 | 0,5825 | 0,58896 | 0,58958 |
| 5 | **Ranker v4** | **0,5857** | **0,59212** | **0,59274** |

```mermaid
---
config:
  xyChart:
    width: 900
    height: 480
  themeVariables:
    xyChart:
      plotColorPalette: "#1E3A5F, #94A3B8"
---
xychart-beta
    title "Score Private Kaggle par version"
    x-axis ["Baseline", "Co-visitation", "Ranker v1", "Ranker v2+v3", "Ranker v4"]
    y-axis "Score Private" 0.40 --> 0.62
    bar [0.48933, 0.56713, 0.58060, 0.58896, 0.59212]
    line [0.60382, 0.60382, 0.60382, 0.60382, 0.60382]
```

<sub>Figure 5 — Score Private par version ; la ligne horizontale indique la 3ᵉ place (0,60382). L'axe commence à 0,40.</sub>

Détail par objectif (validation locale, 200 000 sessions) :

| Version | Recall clicks | Recall carts | Recall orders | Recall MAX des candidats |
|---|:-:|:-:|:-:|:-:|
| Ranker v1 | 0,5245 | 0,4193 | 0,6601 | 0,6083 |
| Ranker v2+v3 | 0,5374 | 0,4288 | 0,6668 | 0,6443 |
| **Ranker v4** | **0,5446** | **0,4327** | **0,6690** | 0,6443 |

Features les plus importantes (gain, LightGBM v4) :

| Rang | clicks | carts | orders |
|:-:|---|---|---|
| 1 | `h_pos` | `h_pos` | `h_since` |
| 2 | `rk_last` | `h_since` | `h_pos` |
| 3 | `w2v_last` | `rk_lastco` | `rk_lastco` |

---

## 5. Structure du dépôt

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Georgia, 'Noto Serif', serif","primaryColor":"#EEF2F8","primaryBorderColor":"#1E3A5F","primaryTextColor":"#0F1E33","lineColor":"#475569","clusterBkg":"#F8FAFC","clusterBorder":"#94A3B8"}}}%%
flowchart LR
    DS[("Datasets Parquet<br/>R. Osmulski")]
    N1["01 · EDA"]
    N2["02 · Baseline<br/>fonction evaluate"]
    N3["03 · Co-visitation"]
    N6["06 · Word2Vec"]
    N4["04 · Ranker v1"]
    N5["05 · Ranker v2+v3"]
    N7["07 · Ranker v4<br/>solution finale"]
    SUB[["submission.csv<br/>Private 0,59212"]]

    DS --> N1 --> N2
    DS --> N3 & N6
    N3 -->|"covis_*.parquet"| N4 --> N5 --> N7
    N6 -->|"w2v_*.npy"| N7
    N7 --> SUB

    classDef data fill:#F1F5F9,stroke:#64748B,color:#0F1E33
    classDef pre fill:#E6F4EF,stroke:#0F766E,color:#0F3D36
    classDef stage fill:#E8EEF8,stroke:#1E3A5F,color:#0F1E33
    classDef key fill:#1E3A5F,stroke:#1E3A5F,color:#FFFFFF
    class DS data
    class N3,N6 pre
    class N1,N2,N4,N5 stage
    class N7,SUB key
```

<sub>Figure 6 — Enchaînement des notebooks et fichiers échangés.</sub>


```text
otto-recommender-system/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── diagrams/                     # sources Mermaid des schémas (.mmd)
│   └── figures/                      # schémas exportés (SVG + PNG) et graphical abstract
├── notebooks/
│   ├── 01_setup_eda.ipynb            # chargement + analyse exploratoire
│   ├── 02_baseline.ipynb             # baseline + fonction d'évaluation locale
│   ├── 03_covisitation.ipynb         # 3 matrices de co-visitation (val + full)
│   ├── 04_ranker_v1.ipynb            # premier ranker LightGBM
│   ├── 05_ranker_v2.ipynb            # candidats élargis + nouvelles features
│   ├── 06_word2vec.ipynb             # embeddings des produits
│   └── 07_ranker_v4.ipynb            # solution finale
└── results/
    └── scores.md                     # historique des soumissions
```

Les données, matrices, vecteurs et modèles (plusieurs Go) ne sont pas versionnés : ils sont régénérés par les notebooks.

---

## 6. Reproduire les résultats

Les notebooks tournent sur **Kaggle Notebooks** (CPU, 30 Go de RAM, sans GPU).

**Données d'entrée :**
- [`otto-full-optimized-memory-footprint`](https://www.kaggle.com/datasets/radek1/otto-full-optimized-memory-footprint)
- [`otto-train-and-test-data-for-local-validation`](https://www.kaggle.com/datasets/radek1/otto-train-and-test-data-for-local-validation)

**Ordre d'exécution de la solution finale :**

| Étape | Notebook | Inputs | Durée (CPU) |
|:-:|---|---|:-:|
| 1 | `03_covisitation` | 2 datasets | ≈ 45 min |
| 2 | `06_word2vec` | 2 datasets (Internet activé) | ≈ 55 min |
| 3 | `07_ranker_v4` | 2 datasets + sorties de 03 et 06 | ≈ 3 h 50 |

Chaque notebook a un drapeau `DEBUG` : `True` pour un test rapide sur un échantillon, `False` pour le calcul complet (via *Save Version → Save & Run All*).

```bash
git clone https://github.com/<votre-utilisateur>/otto-recommender-system.git
cd otto-recommender-system
pip install -r requirements.txt
```

---

## 7. Enseignements

1. **Une validation locale fiable d'abord**, pour mesurer chaque idée sans soumettre.
2. **Le plafond, ce sont les candidats** : élargir les voisins a fait passer le Recall MAX de 0,608 à 0,644.
3. **La récence domine** pour les trois objectifs (`h_pos`, `h_since`, `w2v_last`).
4. **Un modèle par objectif** répond directement à l'aspect multi-objectif.
5. **Rendements décroissants** : +0,078, +0,013, +0,008, +0,003.
6. **L'ensemble apporte peu (+0,0005)** : LightGBM et XGBoost apprennent presque la même fonction sur les mêmes features.

**Perspectives :** entraîner sur toutes les sessions de validation, diversifier les sources de candidats, ajouter un modèle séquentiel (SASRec, BERT4Rec).

---

## 8. Références

- A. Wand et al. *OTTO – Multi-Objective Recommender System*. Kaggle, 2022.
- OTTO. [*OTTO Recommender Systems Dataset*](https://github.com/otto-de/recsys-dataset).
- R. Osmulski. Jeux de données Parquet et découpage de validation locale. Kaggle.
- C. Deotte. *Candidate ReRank Model*. Kaggle Notebooks.
- T. Mikolov et al. *Efficient Estimation of Word Representations in Vector Space*. 2013.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS, 2017.
- T. Chen, C. Guestrin. *XGBoost: A Scalable Tree Boosting System*. KDD, 2016.

---

<div align="center">

**Yasmine** · Master Big Data et Systèmes Intelligents · Faculté des Sciences Dhar El Mahraz, Fès

</div>
