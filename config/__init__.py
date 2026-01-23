# =============================================================================
# Configuration Centrale du Projet ML - Classification des Genres Musicaux
# =============================================================================
"""
Ce module centralise toutes les constantes et configurations du projet.
Importer depuis ce module pour éviter la duplication de code dans les notebooks.

Usage:
    from config import *
    # ou
    from config import RANDOM_STATE, DATA_PATH, AUDIO_FEATURES
"""

import numpy as np

# =============================================================================
# Chemins des fichiers
# =============================================================================
DATA_PATH = 'dataset.csv'
OUTPUT_DIR = 'output/'

# =============================================================================
# Constantes générales
# =============================================================================
RANDOM_STATE = 42

# =============================================================================
# Features du dataset
# =============================================================================

# Features audio de base (caractéristiques Spotify)
AUDIO_FEATURES = [
    'energy', 'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo'
]

# Features numériques complètes pour le preprocessing
NUMERIC_FEATURES = [
    'energy', 'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo',
    'danceability', 'duration_ms', 'popularity'
]

# Features catégorielles
CATEGORICAL_FEATURES = ['explicit', 'mode', 'key', 'time_signature']

# Variable cible
TARGET = 'track_genre'

# =============================================================================
# Sélection des genres (Méthodologie Goldilocks)
# =============================================================================

# Les 10 genres sélectionnés selon les critères Goldilocks
SELECTED_GENRES = [
'disney', 'world-music', 'guitar', 'new-age', 'british', 'j-pop', 'french', 'classical', 'comedy', 'children'
]

# Critères de sélection Goldilocks
GOLDILOCKS_CRITERIA = {
    'min_count': 500,           # Minimum de morceaux par genre
    'min_stable_features': 3,   # Minimum de features avec corrélation stable
    'max_correlation': 0.85,    # Maximum de corrélation autorisé
    'corr_lower_bound': 0.3,    # Borne inférieure pour corrélation stable
    'corr_upper_bound': 0.85    # Borne supérieure pour corrélation stable
}

# =============================================================================
# Configuration de la visualisation
# =============================================================================
PLOT_STYLE = 'seaborn-v0_8-whitegrid'
PLOT_PALETTE = 'husl'
DEFAULT_FIGSIZE = (12, 6)
LARGE_FIGSIZE = (16, 8)

# =============================================================================
# Configuration du Train/Test Split
# =============================================================================
TEST_SIZE = 0.20

# =============================================================================
# Descriptions des features audio (documentation Spotify)
# =============================================================================
FEATURE_DESCRIPTIONS = {
    'energy': "Mesure l'intensité et l'activité perceptible du morceau (0.0 à 1.0)",
    'loudness': "Volume global du morceau en décibels (dB), typiquement -60 à 0 dB",
    'speechiness': "Détecte la présence de paroles parlées (0.0 à 1.0)",
    'acousticness': "Mesure si le morceau est acoustique (0.0 à 1.0)",
    'instrumentalness': "Prédit si le morceau ne contient pas de voix (0.0 à 1.0)",
    'liveness': "Détecte la présence d'un public dans l'enregistrement (0.0 à 1.0)",
    'valence': "Positivité musicale transmise (0.0=triste, 1.0=joyeux)",
    'tempo': "Tempo estimé en battements par minute (BPM)",
    'danceability': "Aptitude du morceau à la danse (0.0 à 1.0)",
    'duration_ms': "Durée du morceau en millisecondes",
    'popularity': "Popularité du morceau (0 à 100)",
    'explicit': "Indique si le morceau contient du contenu explicite",
    'mode': "Mode musical (0 = mineur, 1 = majeur)",
    'key': "Tonalité du morceau (0-11, notation pitch class)",
    'time_signature': "Signature temporelle (nombre de temps par mesure)"
}


def setup_environment():
    """
    Configure l'environnement de travail (random seed, warnings, etc.)
    À appeler au début de chaque notebook.
    """
    import warnings
    warnings.filterwarnings('ignore')
    np.random.seed(RANDOM_STATE)
    print(f"Environnement configuré avec RANDOM_STATE={RANDOM_STATE}")


def setup_plotting():
    """
    Configure le style de visualisation matplotlib/seaborn.
    À appeler au début de chaque notebook.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.style.use(PLOT_STYLE)
    sns.set_palette(PLOT_PALETTE)
    print(f"Style de visualisation configuré: {PLOT_STYLE}, palette: {PLOT_PALETTE}")
