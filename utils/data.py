# =============================================================================
# Fonctions de Chargement et Filtrage des Données
# =============================================================================
"""
Fonctions utilitaires pour le chargement et le filtrage des données.

Usage:
    from utils.data import load_and_filter_data, apply_goldilocks_criteria
"""

import os
import pandas as pd

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import (
    DATA_PATH, AUDIO_FEATURES, SELECTED_GENRES,
    GOLDILOCKS_CRITERIA
)


def load_full_dataset(data_path=None):
    """
    Charge le dataset complet.

    Parameters
    ----------
    data_path : str, optional
        Chemin vers le fichier CSV (utilise DATA_PATH par défaut)

    Returns
    -------
    pd.DataFrame
        Dataset complet
    """
    if data_path is None:
        data_path = DATA_PATH
    return pd.read_csv(data_path)


def apply_goldilocks_criteria(df, audio_features=None, criteria=None):
    """
    Applique les critères Goldilocks pour sélectionner les genres équilibrés.
    Analyse les corrélations entre TOUTES les paires de features audio.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset complet
    audio_features : list, optional
        Liste des features audio à analyser
    criteria : dict, optional
        Dictionnaire des critères de sélection

    Returns
    -------
    tuple
        (DataFrame des résultats par genre, liste des genres sélectionnés)
    """
    if audio_features is None:
        audio_features = AUDIO_FEATURES
    if criteria is None:
        criteria = GOLDILOCKS_CRITERIA

    genre_results = []
    for genre, group in df.groupby('track_genre'):
        # Matrice de corrélation complète entre toutes les features audio
        corr_matrix = group[audio_features].corr().abs()

        # Extraire uniquement le triangle supérieur (sans la diagonale)
        # pour éviter les doublons et les auto-corrélations (=1)
        mask_upper = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        corrs = corr_matrix.where(mask_upper).stack()

        # Nombre total de paires
        n_features = len(audio_features)
        total_pairs = n_features * (n_features - 1) // 2

        # Identifier les paires avec corrélation "stable" (ni trop faible, ni trop forte)
        stable_mask = (corrs >= criteria['corr_lower_bound']) & (corrs <= criteria['corr_upper_bound'])

        stats = {
            'genre': genre,
            'count': len(group),
            'total_pairs': total_pairs,
            'max_corr': corrs.max(),
            'min_corr': corrs.min(),
            'mean_corr': corrs.mean(),
            'n_stable_pairs': stable_mask.sum(),
            'pct_stable_pairs': stable_mask.sum() / total_pairs * 100,
            'avg_stable_corr': corrs[stable_mask].mean() if stable_mask.any() else 0,
            # Nombre de paires avec corrélation très forte (potentiellement problématique)
            'n_high_corr': (corrs > criteria['max_correlation']).sum()
        }
        genre_results.append(stats)

    df_analysis = pd.DataFrame(genre_results)

    # Filtrage selon les critères (adapté pour les paires)
    filtered = df_analysis[
        (df_analysis['count'] > criteria['min_count']) &
        (df_analysis['n_stable_pairs'] >= criteria['min_stable_features']) &
        (df_analysis['max_corr'] < criteria['max_correlation'])
        ].sort_values(
        by=['n_stable_pairs', 'avg_stable_corr'],
        ascending=False
    ).head(10)

    selected_genres = filtered['genre'].tolist()

    return df_analysis, selected_genres


def load_and_filter_data(data_path=None, selected_genres=None):
    """
    Charge le dataset et filtre les genres sélectionnés.

    Parameters
    ----------
    data_path : str, optional
        Chemin vers le fichier CSV
    selected_genres : list, optional
        Liste des genres à conserver (utilise SELECTED_GENRES par défaut)

    Returns
    -------
    tuple
        (DataFrame filtré, DataFrame complet)
    """
    if selected_genres is None:
        selected_genres = SELECTED_GENRES

    df_full = load_full_dataset(data_path)
    df = df_full[df_full['track_genre'].isin(selected_genres)].copy()

    print("=" * 70)
    print("CHARGEMENT DES DONNÉES")
    print("=" * 70)
    print(f"\nDataset complet : {df_full.shape[0]:,} lignes × {df_full.shape[1]} colonnes")
    print(f"Genres sélectionnés : {selected_genres}")
    print(f"Dataset filtré : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")

    return df, df_full


def get_train_test_data(artifacts_path='output/preprocessing_artifacts.joblib'):
    """
    Charge les données d'entraînement et de test pré-traitées.

    Parameters
    ----------
    artifacts_path : str
        Chemin vers le fichier d'artefacts

    Returns
    -------
    dict
        Dictionnaire contenant X_train, X_test, y_train, y_test, etc.
    """
    import joblib
    return joblib.load(artifacts_path)


def print_dataset_info(df, name="Dataset"):
    """
    Affiche les informations de base sur un DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame à analyser
    name : str
        Nom du dataset pour l'affichage
    """
    print(f"\n>>> {name}")
    print("-" * 50)
    print(f"Shape : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    print(f"Mémoire : {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    if 'track_genre' in df.columns:
        print(f"Genres : {df['track_genre'].nunique()} uniques")
        print(f"Distribution : {df['track_genre'].value_counts().to_dict()}")


def check_missing_values(df, features=None):
    """
    Vérifie les valeurs manquantes et les zéros dans le DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame à analyser
    features : list, optional
        Liste des colonnes à vérifier (toutes par défaut)

    Returns
    -------
    pd.DataFrame
        Résumé des valeurs manquantes et zéros
    """
    if features is None:
        features = df.columns.tolist()

    missing = df[features].isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    zeros = (df[features] == 0).sum()
    zeros_pct = (zeros / len(df) * 100).round(2)

    result = pd.DataFrame({
        'NaN': missing,
        'NaN (%)': missing_pct,
        'Zéros': zeros,
        'Zéros (%)': zeros_pct
    })

    return result[(result['NaN'] > 0) | (result['Zéros'] > 0)]
