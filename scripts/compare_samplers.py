#!/usr/bin/env python3
"""
Compare SMOTE variant samplers on the same dataset.

Trains a pipeline with each sampler and reports balanced accuracy,
helping you choose the best resampling strategy for your data.

Usage:
    python scripts/compare_samplers.py
    python scripts/compare_samplers.py --config config/default.yaml
    python scripts/compare_samplers.py --samplers smote borderline_smote smote_enn
    python scripts/compare_samplers.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preparation import prepare_data
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.builder import build_pipeline
from src.samplers.registry import list_samplers
from src.training.trainer import train_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--samplers",
        nargs="+",
        default=None,
        help=(
            "Sampler types to compare. Defaults to all available. "
            f"Choices: {list_samplers()}"
        ),
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Prepare data once
    X_train, X_test, y_train, y_test = prepare_data(config)

    samplers_to_test = args.samplers or list_samplers()

    # smotenc and smoten require special data; skip in generic comparison
    skip = {"smotenc", "smoten"}
    samplers_to_test = [s for s in samplers_to_test if s not in skip]

    results = {}

    for sampler_name in samplers_to_test:
        logger.info("-" * 60)
        logger.info("Testing sampler: %s", sampler_name)
        logger.info("-" * 60)

        run_config = {
            **config,
            "sampler": {
                "type": sampler_name,
                "params": {"random_state": 42, "sampling_strategy": "auto"},
            },
        }

        try:
            pipeline = build_pipeline(run_config)
            pipeline = train_pipeline(pipeline, X_train, y_train)
            y_pred = pipeline.predict(X_test)
            metrics = evaluate_predictions(y_test, y_pred)
            results[sampler_name] = metrics["balanced_accuracy"]
        except Exception as e:
            logger.warning("Sampler %s failed: %s", sampler_name, e)
            results[sampler_name] = None

    # Summary
    logger.info("=" * 60)
    logger.info("Comparison Summary")
    logger.info("=" * 60)
    logger.info("%-20s  %s", "Sampler", "Balanced Accuracy")
    logger.info("-" * 42)
    for name, score in sorted(results.items(), key=lambda x: x[1] or 0, reverse=True):
        if score is not None:
            logger.info("%-20s  %.4f", name, score)
        else:
            logger.info("%-20s  FAILED", name)


if __name__ == "__main__":
    main()
