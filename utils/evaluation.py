# =============================================================================
# Fonctions d'Évaluation des Modèles
# =============================================================================
"""
Fonctions utilitaires pour l'évaluation des modèles de classification.

Usage:
    from utils.evaluation import evaluate_model_cv, print_cv_results, train_and_evaluate
"""

import os
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_STATE, OUTPUT_DIR


def evaluate_model_cv(model, X, y, cv=5, model_name="Model"):
    """
    Évalue un modèle avec validation croisée stratifiée.

    Parameters
    ----------
    model : estimator sklearn
        Le modèle à évaluer
    X : array-like
        Features d'entraînement
    y : array-like
        Labels d'entraînement
    cv : int
        Nombre de folds pour la validation croisée
    model_name : str
        Nom du modèle pour l'affichage

    Returns
    -------
    dict
        Dictionnaire contenant les scores moyens et écarts-types
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    scoring = ['accuracy', 'f1_weighted']

    cv_results = cross_validate(
        model, X, y,
        cv=skf,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )

    results = {
        'model_name': model_name,
        'accuracy_train_mean': cv_results['train_accuracy'].mean(),
        'accuracy_train_std': cv_results['train_accuracy'].std(),
        'accuracy_test_mean': cv_results['test_accuracy'].mean(),
        'accuracy_test_std': cv_results['test_accuracy'].std(),
        'f1_train_mean': cv_results['train_f1_weighted'].mean(),
        'f1_train_std': cv_results['train_f1_weighted'].std(),
        'f1_test_mean': cv_results['test_f1_weighted'].mean(),
        'f1_test_std': cv_results['test_f1_weighted'].std(),
        'fit_time_mean': cv_results['fit_time'].mean(),
        'fit_time_std': cv_results['fit_time'].std()
    }

    return results


def print_cv_results(results):
    """
    Affiche les résultats de validation croisée de manière formatée.

    Parameters
    ----------
    results : dict
        Dictionnaire de résultats retourné par evaluate_model_cv()
    """
    print(f"\n{'='*60}")
    print(f"RÉSULTATS : {results['model_name']}")
    print(f"{'='*60}")
    print(f"\n  Accuracy (CV) :")
    print(f"    - Train : {results['accuracy_train_mean']:.4f} (+/- {results['accuracy_train_std']:.4f})")
    print(f"    - Valid : {results['accuracy_test_mean']:.4f} (+/- {results['accuracy_test_std']:.4f})")
    print(f"\n  F1-Score Weighted (CV) :")
    print(f"    - Train : {results['f1_train_mean']:.4f} (+/- {results['f1_train_std']:.4f})")
    print(f"    - Valid : {results['f1_test_mean']:.4f} (+/- {results['f1_test_std']:.4f})")
    print(f"\n  Temps d'entraînement moyen : {results['fit_time_mean']:.2f}s (+/- {results['fit_time_std']:.2f}s)")


def train_and_evaluate(model, X_train, y_train, X_test, y_test, label_encoder=None, model_name="Model"):
    """
    Entraîne un modèle sur l'ensemble d'entraînement et l'évalue sur le test set.

    Parameters
    ----------
    model : estimator sklearn
        Le modèle à entraîner
    X_train : array-like
        Features d'entraînement
    y_train : array-like
        Labels d'entraînement
    X_test : array-like
        Features de test
    y_test : array-like
        Labels de test
    label_encoder : LabelEncoder, optional
        Encodeur de labels (pour le décodage)
    model_name : str
        Nom du modèle pour l'affichage

    Returns
    -------
    tuple
        (model entraîné, dict des métriques, prédictions sur test)
    """
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    metrics = {
        'model_name': model_name,
        'accuracy_train': accuracy_score(y_train, y_pred_train),
        'accuracy_test': accuracy_score(y_test, y_pred_test),
        'f1_train': f1_score(y_train, y_pred_train, average='weighted'),
        'f1_test': f1_score(y_test, y_pred_test, average='weighted')
    }

    return model, metrics, y_pred_test


def save_model(model, model_name, output_dir=None):
    """
    Sauvegarde un modèle avec joblib.

    Parameters
    ----------
    model : estimator sklearn
        Le modèle à sauvegarder
    model_name : str
        Nom du modèle (utilisé pour le nom de fichier)
    output_dir : str, optional
        Dossier de sortie (utilise OUTPUT_DIR par défaut)

    Returns
    -------
    str
        Chemin du fichier sauvegardé
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR

    filename = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    filepath = os.path.join(output_dir, f"{filename}.joblib")

    joblib.dump(model, filepath)
    print(f"  Modèle sauvegardé : {filepath}")

    return filepath


def load_model(filepath):
    """
    Charge un modèle sauvegardé avec joblib.

    Parameters
    ----------
    filepath : str
        Chemin vers le fichier .joblib

    Returns
    -------
    estimator
        Le modèle chargé
    """
    return joblib.load(filepath)
