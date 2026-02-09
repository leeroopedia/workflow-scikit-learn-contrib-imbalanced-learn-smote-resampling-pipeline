"""
Registry of SMOTE-family samplers.

Provides a unified interface for creating any SMOTE variant based on a
string identifier and parameter dictionary. This simplifies configuration-
driven sampler selection.
"""

import logging
from typing import Any, Dict, List

from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import (
    ADASYN,
    SMOTE,
    SMOTEN,
    SMOTENC,
    BorderlineSMOTE,
    KMeansSMOTE,
    SVMSMOTE,
)

logger = logging.getLogger(__name__)

# Maps config string identifiers to sampler classes
_SAMPLER_REGISTRY: Dict[str, type] = {
    "smote": SMOTE,
    "smotenc": SMOTENC,
    "smoten": SMOTEN,
    "adasyn": ADASYN,
    "borderline_smote": BorderlineSMOTE,
    "svm_smote": SVMSMOTE,
    "kmeans_smote": KMeansSMOTE,
    "smote_enn": SMOTEENN,
    "smote_tomek": SMOTETomek,
}


def list_samplers() -> List[str]:
    """Return available sampler identifiers.

    Returns:
        Sorted list of sampler type strings accepted by create_sampler.
    """
    return sorted(_SAMPLER_REGISTRY.keys())


def create_sampler(sampler_type: str, params: Dict[str, Any] = None) -> Any:
    """Create a sampler instance from a type string and parameters.

    Args:
        sampler_type: One of the registered sampler identifiers
                      (e.g., 'smote', 'borderline_smote', 'smote_enn').
        params: Keyword arguments passed to the sampler constructor.
                Unknown parameters for a given sampler are silently ignored.

    Returns:
        Configured (unfitted) sampler instance.

    Raises:
        ValueError: If sampler_type is not in the registry.

    Example:
        >>> sampler = create_sampler("smote", {"k_neighbors": 5, "random_state": 42})
        >>> print(type(sampler).__name__)
        SMOTE
    """
    if params is None:
        params = {}

    sampler_type = sampler_type.lower().strip()

    if sampler_type not in _SAMPLER_REGISTRY:
        available = ", ".join(list_samplers())
        raise ValueError(
            f"Unknown sampler type '{sampler_type}'. Available: {available}"
        )

    cls = _SAMPLER_REGISTRY[sampler_type]

    # Filter params to only those accepted by the constructor
    import inspect
    valid_params = inspect.signature(cls.__init__).parameters
    filtered = {k: v for k, v in params.items() if k in valid_params}

    sampler = cls(**filtered)
    logger.info("Created sampler: %s(%s)", cls.__name__, filtered)
    return sampler
