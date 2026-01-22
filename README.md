# Classification Multi-Classe des Genres Musicaux

Projet de Machine Learning - IMT S6

## Objectif

Prédire le **genre musical** (`track_genre`) d'un morceau Spotify à partir de ses caractéristiques audio numériques (energy, acousticness, tempo, etc.).

## Méthodologie "Goldilocks"

Sélection de **10 genres** avec des corrélations équilibrées (0.3 < |corr| < 0.85) pour éviter les données trop faciles ou trop bruitées :

`comedy`, `german`, `hardcore`, `idm`, `iranian`, `new-age`, `piano`, `power-pop`, `show-tunes`, `world-music`

- ~1000 morceaux par genre
- Classes parfaitement équilibrées

## Structure du Projet

| Notebook | Description |
|----------|-------------|
| [exploration_multiclasse.ipynb](exploration_multiclasse.ipynb) | EDA, sélection des genres, analyse des distributions |
| [preprocessing_unsupervised.ipynb](preprocessing_unsupervised.ipynb) | Pipeline de pré-traitement, K-Means, PCA |
| [modeling_baseline.ipynb](modeling_baseline.ipynb) | Entraînement des modèles baseline |
| [finetuning_evaluation.ipynb](finetuning_evaluation.ipynb) | Optimisation hyperparamètres, évaluation finale |

## Pipeline de Traitement

1. **Train/Test Split** : 80/20 stratifié
2. **Features numériques** (11) : StandardScaler
3. **Features catégorielles** (4) : OneHotEncoder
4. **Total** : 32 features après encodage

## Modèles Comparés

| Modèle | Accuracy Test | F1-Score |
|--------|--------------|----------|
| Logistic Regression (Softmax) | 0.621 | 0.612 |
| Random Forest | 0.786 | 0.785 |
| **HistGradientBoosting** | **0.801** | **0.802** |

## Résultats Clés

### Genres les mieux classés (F1-score)
1. **Comedy** : 0.95 - Signature audio très distinctive (speechiness élevé)
2. **Iranian** : 0.92 - Caractéristiques musicales uniques
3. **IDM** : 0.86 - Instrumentalness élevé

### Genres les plus confondus
- `new-age` <-> `piano` (similarité acoustique)
- `power-pop` <-> `hardcore` (energy similaire)

### Top 3 Features les plus importantes
1. **Popularity** (0.36) - Influence majeure
2. **Instrumentalness** (0.13) - Distingue les genres vocaux/instrumentaux
3. **Acousticness** (0.11) - Sépare les genres acoustiques/électroniques

## Analyse Non Supervisée (K-Means)

- **Silhouette Score** : 0.18
- **Adjusted Rand Index** : 0.23
- Le clustering ne retrouve pas naturellement les 10 genres, confirmant le chevauchement des caractéristiques audio entre genres.

## Conclusion

- Un modèle supervisé (HistGradientBoosting) atteint **80% d'accuracy** sur 10 genres
- Les genres avec des signatures audio distinctives (comedy, iranian) sont bien classés
- Les genres acoustiques (piano, new-age) sont difficiles à distinguer
- La **popularity** est la feature la plus discriminante, suivie de l'**instrumentalness**

### Limitations
- Certains genres partagent des caractéristiques audio similaires
- La popularité biaise potentiellement la classification
- 10 genres sur 114 disponibles

### Perspectives
- Tester d'autres features (paroles, métadonnées artiste)
- Explorer des architectures deep learning
- Augmenter le nombre de genres

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Source : 
- [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
- [Spotify Tracks Dataset](https://drive.google.com/file/d/1wyXgXGPw3BtdTx2lk2OGFKmZe5Bd7x7p/view?usp=sharing)

- 114 000 morceaux
- 114 genres
- 21 colonnes (caractéristiques audio + métadonnées)

## Auteurs

Titouan Cocheril
Adam Guillouet
