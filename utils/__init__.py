# =============================================================================
# Module Utils - Fonctions Utilitaires du Projet ML
# =============================================================================
"""
Ce module regroupe les fonctions utilitaires réutilisables dans les notebooks.

Sous-modules:
    - evaluation: Fonctions d'évaluation des modèles
    - plotting: Fonctions de visualisation
    - data: Fonctions de chargement et filtrage des données

Usage:
    from utils import evaluate_model_cv, print_cv_results, train_and_evaluate
    from utils.evaluation import evaluate_model_cv
    from utils.plotting import plot_confusion_matrix
"""

from utils.evaluation import (
    evaluate_model_cv,
    print_cv_results,
    train_and_evaluate,
    save_model,
    load_model
)

from utils.plotting import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_cv_comparison
)

from utils.data import (
    load_and_filter_data,
    apply_goldilocks_criteria
)

__all__ = [
    # Evaluation
    'evaluate_model_cv',
    'print_cv_results',
    'train_and_evaluate',
    'save_model',
    'load_model',
    # Plotting
    'plot_confusion_matrix',
    'plot_feature_importance',
    'plot_cv_comparison',
    # Data
    'load_and_filter_data',
    'apply_goldilocks_criteria'
]
