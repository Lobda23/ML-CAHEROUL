# =============================================================================
# Fonctions de Visualisation
# =============================================================================
"""
Fonctions utilitaires pour la visualisation des résultats.

Usage:
    from utils.plotting import plot_confusion_matrix, plot_feature_importance
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, DEFAULT_FIGSIZE, LARGE_FIGSIZE


def plot_confusion_matrix(y_true, y_pred, label_encoder, model_name, save_path=None, figsize=(10, 8)):
    """
    Affiche et sauvegarde la matrice de confusion.

    Parameters
    ----------
    y_true : array-like
        Labels réels
    y_pred : array-like
        Labels prédits
    label_encoder : LabelEncoder
        Encodeur pour obtenir les noms des classes
    model_name : str
        Nom du modèle pour le titre
    save_path : str, optional
        Chemin pour sauvegarder la figure
    figsize : tuple
        Taille de la figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    disp.plot(ax=ax, cmap='Blues', values_format='d')

    ax.set_title(f'Matrice de Confusion - {model_name}', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Matrice sauvegardée : {save_path}")

    plt.show()


def plot_confusion_matrix_normalized(y_true, y_pred, label_encoder, model_name,
                                      save_path=None, figsize=(18, 7)):
    """
    Affiche la matrice de confusion en version absolue et normalisée côte à côte.

    Parameters
    ----------
    y_true : array-like
        Labels réels
    y_pred : array-like
        Labels prédits
    label_encoder : LabelEncoder
        Encodeur pour obtenir les noms des classes
    model_name : str
        Nom du modèle pour le titre
    save_path : str, optional
        Chemin pour sauvegarder la figure
    figsize : tuple
        Taille de la figure
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Matrice brute
    disp1 = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    disp1.plot(ax=axes[0], cmap='Blues', values_format='d')
    axes[0].set_title('Matrice de Confusion (Valeurs Absolues)', fontsize=12, fontweight='bold')
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')

    # Matrice normalisée
    disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_normalized, display_labels=label_encoder.classes_)
    disp2.plot(ax=axes[1], cmap='Blues', values_format='.2f')
    axes[1].set_title('Matrice de Confusion (Normalisée par Ligne)', fontsize=12, fontweight='bold')
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha='right')

    plt.suptitle(f'{model_name}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Figure sauvegardée : {save_path}")

    plt.show()


def plot_feature_importance(feature_names, importances, model_name, top_n=15,
                            save_path=None, figsize=(10, 8)):
    """
    Affiche l'importance des features.

    Parameters
    ----------
    feature_names : list
        Noms des features
    importances : array-like
        Valeurs d'importance
    model_name : str
        Nom du modèle pour le titre
    top_n : int
        Nombre de features à afficher
    save_path : str, optional
        Chemin pour sauvegarder la figure
    figsize : tuple
        Taille de la figure
    """
    import pandas as pd

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    fig, ax = plt.subplots(figsize=figsize)

    top_features = importance_df.head(top_n)
    sns.barplot(data=top_features, x='importance', y='feature', palette='viridis', ax=ax)

    ax.set_xlabel('Importance', fontsize=11)
    ax.set_ylabel('Feature', fontsize=11)
    ax.set_title(f'{model_name} - Top {top_n} Feature Importances', fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Figure sauvegardée : {save_path}")

    plt.show()

    return importance_df


def plot_cv_comparison(cv_results_list, metrics_list, figsize=(14, 5)):
    """
    Affiche une comparaison visuelle des performances de plusieurs modèles.

    Parameters
    ----------
    cv_results_list : list of dict
        Liste des résultats de validation croisée
    metrics_list : list of dict
        Liste des métriques sur le test set
    figsize : tuple
        Taille de la figure
    """
    import numpy as np

    models = [r['model_name'] for r in cv_results_list]
    n_models = len(models)
    colors = plt.cm.Set2(np.linspace(0, 1, n_models))

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    x = np.arange(n_models)
    width = 0.35

    # Accuracy
    accuracy_cv = [r['accuracy_test_mean'] for r in cv_results_list]
    accuracy_std = [r['accuracy_test_std'] for r in cv_results_list]
    accuracy_test = [m['accuracy_test'] for m in metrics_list]

    bars1 = axes[0].bar(x - width/2, accuracy_cv, width, label='CV (5-fold)',
                        color=colors, alpha=0.7, yerr=accuracy_std, capsize=5)
    bars2 = axes[0].bar(x + width/2, accuracy_test, width, label='Test Set',
                        color=colors, edgecolor='black', linewidth=2)

    axes[0].set_ylabel('Accuracy', fontsize=11)
    axes[0].set_title('Comparaison Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha='right')
    axes[0].legend()
    axes[0].set_ylim(0, 1)
    axes[0].grid(axis='y', alpha=0.3)

    for bar, val in zip(bars2, accuracy_test):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # F1-Score
    f1_cv = [r['f1_test_mean'] for r in cv_results_list]
    f1_std = [r['f1_test_std'] for r in cv_results_list]
    f1_test = [m['f1_test'] for m in metrics_list]

    bars3 = axes[1].bar(x - width/2, f1_cv, width, label='CV (5-fold)',
                        color=colors, alpha=0.7, yerr=f1_std, capsize=5)
    bars4 = axes[1].bar(x + width/2, f1_test, width, label='Test Set',
                        color=colors, edgecolor='black', linewidth=2)

    axes[1].set_ylabel('F1-Score (weighted)', fontsize=11)
    axes[1].set_title('Comparaison F1-Score', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15, ha='right')
    axes[1].legend()
    axes[1].set_ylim(0, 1)
    axes[1].grid(axis='y', alpha=0.3)

    for bar, val in zip(bars4, f1_test):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.suptitle('Comparaison des Performances des Modèles', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def plot_learning_curves(train_sizes, train_scores_mean, train_scores_std,
                         test_scores_mean, test_scores_std, model_name,
                         save_path=None, figsize=(16, 6)):
    """
    Affiche les courbes d'apprentissage.

    Parameters
    ----------
    train_sizes : array-like
        Tailles des ensembles d'entraînement
    train_scores_mean : array-like
        Scores moyens sur train
    train_scores_std : array-like
        Écarts-types sur train
    test_scores_mean : array-like
        Scores moyens sur validation
    test_scores_std : array-like
        Écarts-types sur validation
    model_name : str
        Nom du modèle
    save_path : str, optional
        Chemin pour sauvegarder
    figsize : tuple
        Taille de la figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Learning Curves
    ax1.plot(train_sizes, train_scores_mean, 'o-', color='#2ecc71',
             linewidth=2, markersize=8, label='Score Train')
    ax1.fill_between(train_sizes,
                     train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std,
                     alpha=0.15, color='#2ecc71')

    ax1.plot(train_sizes, test_scores_mean, 'o-', color='#e74c3c',
             linewidth=2, markersize=8, label='Score Validation')
    ax1.fill_between(train_sizes,
                     test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std,
                     alpha=0.15, color='#e74c3c')

    ax1.set_xlabel('Nombre d\'exemples d\'entraînement', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title(f'Learning Curves - {model_name}', fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.5, 1.05)

    # Gap Train-Validation
    gap = train_scores_mean - test_scores_mean
    ax2.plot(train_sizes, gap, 'o-', color='#9b59b6', linewidth=2, markersize=8)
    ax2.fill_between(train_sizes, gap, alpha=0.3, color='#9b59b6')
    ax2.axhline(y=0, color='green', linestyle='--', linewidth=2,
                label='Pas d\'overfitting (gap=0)')
    ax2.set_xlabel('Nombre d\'exemples d\'entraînement', fontsize=12)
    ax2.set_ylabel('Écart Train - Validation', fontsize=12)
    ax2.set_title('Diagnostic d\'Overfitting', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Analyse des Courbes d\'Apprentissage',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Figure sauvegardée : {save_path}")

    plt.show()
