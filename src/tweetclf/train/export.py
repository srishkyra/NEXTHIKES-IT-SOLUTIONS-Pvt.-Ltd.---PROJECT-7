"""Turn the fitted notebook model into the serving file, and write it with its metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tweetclf.features import TextFeatures
from tweetclf.io import read_json, save_model, sha256_file
from tweetclf.models import CalibratedModel, DecisionRule
from tweetclf.pipeline import TextPipeline


def pipeline_from_notebook(builder: Any, model: Any, rule: DecisionRule) -> TextPipeline:
    """Rebuild the pipeline from the notebook's fitted ``FeatureBuilder`` and calibrated model (nothing is refitted).

    The builder must have the shape of the locked model: one text block with a word and a character vectoriser
    and a chi-squared selector. Anything else is refused instead of being converted wrongly.
    """
    blocks = builder.blocks_
    if len(blocks) != 1:
        raise ValueError(f"expected one feature block, found {len(blocks)}")
    block = blocks[0][1]
    analyzers = [part.vec_.get_params()["analyzer"] for part in block.parts_]
    if analyzers != ["word", "char_wb"] or not block.select_k:
        raise ValueError(f"unexpected text block (analyzers {analyzers}, select_k {block.select_k})")
    features = TextFeatures(block.parts_[0].vec_, block.parts_[1].vec_, block.sel_)
    return TextPipeline(features, CalibratedModel(model), rule)


def export_serving_model(pipeline: TextPipeline, results_path: str | Path, directory: str | Path) -> dict[str, Any]:
    """Write ``tweetclf-<model_version>.joblib`` and ``metadata.json`` into ``directory``.

    Everything that describes the model comes from results.json, so the serving file and the results cannot disagree.
    """
    results = read_json(results_path)
    identity, threshold = results["identity"], results["threshold"]
    rule = pipeline.rule
    if (rule.threshold, rule.band_low, rule.band_high) != (threshold["threshold"], threshold["uncertain_band_low"], threshold["uncertain_band_high"]):
        raise ValueError("the decision rule of the pipeline differs from results.json")
    metadata = {
        "model_version": identity["model_version"],
        "model_sha256": identity["model_sha256"],
        "seed": results["experiment"]["seed"],
        "data_hash": results["data"]["data_hash"],
        "split_hash": results["data"]["split_hash"],
        "config_hash": identity["config_hash"],
        "environment_fingerprint": identity["environment_fingerprint"],
        "threshold": threshold["threshold"],
        "uncertain_band": [threshold["uncertain_band_low"], threshold["uncertain_band_high"]],
        "training_rows": results["data"]["train_rows"],
        "selected_features": pipeline.features.n_features,
        "metrics": results["test_metrics"],
        "source": {"notebook_model_sha256": identity["model_sha256"], "results_sha256": sha256_file(results_path)},
    }
    payload = pipeline.to_payload(identity["model_sha256"])
    return save_model(payload, metadata, directory, f"tweetclf-{identity['model_version']}.joblib")
