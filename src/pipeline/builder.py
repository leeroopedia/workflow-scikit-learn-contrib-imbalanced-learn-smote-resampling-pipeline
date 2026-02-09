"""
Pipeline construction for imbalanced classification.

Builds an imblearn Pipeline that chains preprocessing, resampling, and
classification steps. Uses imblearn's Pipeline (not sklearn's) so that
sampler steps with fit_resample are supported during training.
"""

import logging
from typing import Any, Dict

from imblearn.pipeline import Pipeline, make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.samplers import create_sampler

logger = logging.getLogger(__name__)

# Maps config identifiers to classifier constructors
_CLASSIFIER_REGISTRY: Dict[str, type] = {
    "linear_svc": LinearSVC,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "knn": KNeighborsClassifier,
}


def _create_classifier(clf_type: str, params: Dict[str, Any] = None) -> Any:
    """Create a classifier from a type string and parameters.

    Args:
        clf_type: One of 'linear_svc', 'logistic_regression',
                  'random_forest', 'knn'.
        params: Keyword arguments for the classifier constructor.

    Returns:
        Configured (unfitted) classifier instance.

    Raises:
        ValueError: If clf_type is not recognized.
    """
    if params is None:
        params = {}

    clf_type = clf_type.lower().strip()

    if clf_type not in _CLASSIFIER_REGISTRY:
        available = ", ".join(sorted(_CLASSIFIER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown classifier type '{clf_type}'. Available: {available}"
        )

    cls = _CLASSIFIER_REGISTRY[clf_type]
    import inspect
    valid_params = inspect.signature(cls.__init__).parameters
    filtered = {k: v for k, v in params.items() if k in valid_params}

    classifier = cls(**filtered)
    logger.info("Created classifier: %s(%s)", cls.__name__, filtered)
    return classifier


def build_pipeline(config: Dict[str, Any]) -> Pipeline:
    """Build an imblearn Pipeline from configuration.

    Assembles the pipeline in order:
    1. StandardScaler (optional, based on config)
    2. Sampler (SMOTE variant)
    3. Classifier

    The imblearn Pipeline ensures that samplers apply fit_resample during
    fit() and are skipped during predict().

    Args:
        config: Full configuration dictionary with 'sampler', 'classifier',
                and 'preprocessing' sections.

    Returns:
        Configured imblearn Pipeline ready for fitting.

    Example:
        >>> config = {
        ...     "sampler": {"type": "smote", "params": {"random_state": 42}},
        ...     "classifier": {"type": "linear_svc", "params": {"dual": True}},
        ...     "preprocessing": {"scale_features": True},
        ... }
        >>> pipeline = build_pipeline(config)
        >>> print(type(pipeline).__name__)
        Pipeline
    """
    steps = []

    # Step 1: Optional preprocessing
    preproc_cfg = config.get("preprocessing", {})
    if preproc_cfg.get("scale_features", True):
        steps.append(StandardScaler())
        logger.info("Added StandardScaler to pipeline")

    # Step 2: Sampler
    sampler_cfg = config.get("sampler", {})
    sampler = create_sampler(
        sampler_type=sampler_cfg.get("type", "smote"),
        params=sampler_cfg.get("params", {}),
    )
    steps.append(sampler)

    # Step 3: Classifier
    clf_cfg = config.get("classifier", {})
    classifier = _create_classifier(
        clf_type=clf_cfg.get("type", "linear_svc"),
        params=clf_cfg.get("params", {}),
    )
    steps.append(classifier)

    pipeline = make_pipeline(*steps)
    logger.info("Built pipeline with %d steps: %s", len(steps), pipeline.steps)
    return pipeline
