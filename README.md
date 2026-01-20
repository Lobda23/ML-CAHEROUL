# Analyse de Dataset Spotify - Projet ML

Projet d'analyse et de machine learning sur le dataset Spotify Tracks contenant plus de 100 000 morceaux répartis sur 125 genres différents.

## Description du projet

Ce projet analyse les caractéristiques audio de tracks Spotify pour comprendre les patterns musicaux et les relations entre les différentes features audio et la popularité des morceaux.

## Dataset

**Source**: [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

**Caractéristiques du dataset**:
- 125 genres musicaux différents
- Caractéristiques audio pour chaque track (danceability, energy, valence, etc.)
- Score de popularité (0-100)
- Métadonnées (artistes, albums, durée, etc.)

### Colonnes principales

- `track_id`, `artists`, `album_name`, `track_name` - Identifiants
- `popularity` - Score de popularité (0-100)
- `duration_ms` - Durée en millisecondes
- `explicit` - Contenu explicite (boolean)
- `danceability` - Aptitude à la danse (0.0-1.0)
- `energy` - Intensité et activité (0.0-1.0)
- `key` - Tonalité musicale
- `loudness` - Volume global en décibels
- `mode` - Mode majeur/mineur
- `speechiness` - Présence de paroles parlées (0.0-1.0)
- `acousticness` - Niveau acoustique (0.0-1.0)
- `instrumentalness` - Contenu instrumental (0.0-1.0)
- `liveness` - Présence d'audience (0.0-1.0)
- `valence` - Positivité musicale (0.0-1.0)
- `tempo` - Tempo en BPM
- `time_signature` - Signature rythmique
- `track_genre` - Genre musical

## Installation

### Prérequis

- Python 3.8+
- pip

### Installation des dépendances

```bash
pip install pandas numpy matplotlib seaborn scipy jupyter
```

Ou utilisez le fichier requirements.txt :

```bash
pip install -r requirements.txt
```

## Utilisation

### 1. Télécharger le dataset

1. Allez sur [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
2. Téléchargez le fichier CSV
3. Placez-le dans le répertoire du projet sous le nom `dataset.csv`

### 2. Lancer le notebook

```bash
jupyter notebook
```

Ouvrez `spotify_analysis.ipynb` et exécutez les cellules dans l'ordre.

## Contenu du notebook

### Prétraitement des données

- Vérification des valeurs manquantes
- Détection et suppression des doublons
- Conversion des unités (ms → minutes)
- Détection des outliers (méthode IQR)

### Analyses exploratives

- Distribution des genres musicaux
- Analyse de la popularité
- Distribution des caractéristiques audio
- Matrice de corrélation entre features
- Comparaison des caractéristiques par genre
- Identification des genres les plus populaires

### Visualisations

- Histogrammes de distribution
- Boxplots pour détecter les outliers
- Heatmap de corrélation
- Graphiques comparatifs par genre

## Structure du projet

```
ML-CAHEROUL/
├── README.md
├── .gitignore
├── spotify_analysis.ipynb
├── dataset.csv (à télécharger)
└── requirements.txt (optionnel)
```

## Résultats attendus

Le notebook permet de :
- Comprendre la distribution des genres dans le dataset
- Identifier les caractéristiques audio qui influencent la popularité
- Comparer les profils musicaux entre différents genres
- Préparer les données pour des modèles de ML (classification, recommandation)

## Applications potentielles

- Système de recommandation de musique
- Classification automatique de genres
- Prédiction de popularité
- Analyse de tendances musicales

## Auteur

Projet réalisé dans le cadre du cours de Machine Learning - IMT S5

## Licence

Ce projet est à usage éducatif.
