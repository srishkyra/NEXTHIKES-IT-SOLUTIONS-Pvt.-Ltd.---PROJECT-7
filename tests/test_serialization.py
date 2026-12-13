"""The model file, its metadata and every reason to refuse it (R-18)."""

from __future__ import annotations

import json
import shutil

import pytest

from tweetclf import io as tio
from tweetclf.inference import Predictor

pytestmark = [pytest.mark.serialization, pytest.mark.req("R-18")]


@pytest.fixture()
def copy(model_dir, tmp_path):
    """A private copy of the serving folder that a test may damage."""
    target = tmp_path / "model"
    shutil.copytree(model_dir, target, copy_function=shutil.copyfile)  # content only: the serving files are read-only, the copy must be writable
    return target


def edit_metadata(folder, **changes):
    path = folder / "metadata.json"
    meta = json.loads(path.read_text())
    meta.update(changes)
    path.write_text(json.dumps(meta))
    return meta


def test_a_loaded_model_gives_the_same_probabilities_as_the_session_predictor(model_dir, predictor, golden_texts):
    again = Predictor.load(model_dir)
    assert [p.probability for p in again.predict(golden_texts)] == [p.probability for p in predictor.predict(golden_texts)]


def test_the_payload_is_plain_scikit_learn_with_the_expected_parts(model_dir):
    loaded = tio.load_model(model_dir)
    assert loaded.payload["schema_version"] == "1.0" and set(loaded.payload["components"]) == {"word_vectorizer", "char_vectorizer", "selector", "calibrated_classifier"}
    assert set(loaded.payload["decision"]) == {"threshold", "band_low", "band_high"}


def test_the_model_file_needs_no_project_class_to_be_unpickled(model_dir, monkeypatch):
    from joblib.numpy_pickle import NumpyUnpickler

    seen: set[str] = set()
    original = NumpyUnpickler.find_class
    monkeypatch.setattr(NumpyUnpickler, "find_class", lambda self, module, name: (seen.add(module), original(self, module, name))[1])
    tio.load_model(model_dir)
    assert seen and not [m for m in seen if m.startswith("tweetclf")] and {m.split(".")[0] for m in seen} <= {"sklearn", "numpy", "scipy", "joblib", "builtins", "collections", "copyreg", "_codecs"}


def test_metadata_is_complete_and_its_hash_matches_the_file(model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert all(k in meta for k in tio.REQUIRED_METADATA_KEYS) and tio.sha256_file(model_dir / meta["artifact_file"]) == meta["artifact_sha256"]
    assert not any(word in key for key in meta for word in ("time", "date")) and (model_dir / "metadata.json").read_text().endswith("\n")


def test_a_flipped_byte_is_refused(copy):
    path = copy / json.loads((copy / "metadata.json").read_text())["artifact_file"]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(tio.ModelIntegrityError, match="hash"):
        tio.load_model(copy)


def test_a_wrong_pinned_hash_is_refused(model_dir):
    with pytest.raises(tio.ModelIntegrityError, match="pinned"):
        tio.load_model(model_dir, expected_sha256="0" * 64)


def test_the_right_pinned_hash_is_accepted(model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert tio.load_model(model_dir, expected_sha256=meta["artifact_sha256"]).metadata["model_version"] == meta["model_version"]


def test_a_changed_hash_in_the_metadata_is_refused(copy):
    edit_metadata(copy, artifact_sha256="0" * 64)
    with pytest.raises(tio.ModelIntegrityError):
        tio.load_model(copy)


def test_an_unknown_schema_version_is_refused(copy):
    edit_metadata(copy, schema_version="2.0")
    with pytest.raises(tio.SchemaVersionError):
        tio.load_model(copy)


def test_missing_metadata_is_refused(copy):
    (copy / "metadata.json").unlink()
    with pytest.raises(tio.ModelIntegrityError, match="not found"):
        tio.load_model(copy)


def test_an_incomplete_metadata_file_is_refused(copy):
    meta = json.loads((copy / "metadata.json").read_text())
    del meta["seed"]
    (copy / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(tio.ModelIntegrityError, match="incomplete"):
        tio.load_model(copy)


@pytest.mark.parametrize("name", ["../model.joblib", "/etc/passwd"])
def test_an_artifact_name_with_a_path_is_refused(copy, name):
    edit_metadata(copy, artifact_file=name)
    with pytest.raises(tio.ModelIntegrityError, match="plain file name"):
        tio.load_model(copy)


def test_a_missing_model_file_is_refused(copy):
    (copy / json.loads((copy / "metadata.json").read_text())["artifact_file"]).unlink()
    with pytest.raises(tio.ModelIntegrityError, match="not found"):
        tio.load_model(copy)


def test_a_different_model_identity_inside_the_file_is_refused(copy):
    edit_metadata(copy, model_sha256="f" * 64)
    with pytest.raises(tio.ModelIntegrityError, match="identity"):
        tio.load_model(copy)


def test_a_library_version_mismatch_is_a_warning_unless_strict(copy):
    edit_metadata(copy, library_versions={**tio.library_versions(), "numpy": "0.0.1"})
    assert any("numpy" in w for w in tio.load_model(copy).warnings)
    with pytest.raises(tio.VersionMismatchError):
        tio.load_model(copy, strict_versions=True)


def test_a_payload_with_another_schema_is_refused(model_dir, tmp_path):
    loaded = tio.load_model(model_dir)
    tio.save_model({**loaded.payload, "schema_version": "9.9"}, {k: v for k, v in loaded.metadata.items() if k not in ("artifact_file", "artifact_sha256", "library_versions", "schema_version")}, tmp_path, "m.joblib")
    with pytest.raises(tio.SchemaVersionError):
        tio.load_model(tmp_path)


def test_saving_twice_gives_identical_bytes_and_no_temporary_file_is_left(model_dir, tmp_path):
    loaded = tio.load_model(model_dir)
    meta = {k: v for k, v in loaded.metadata.items() if k not in ("artifact_file", "artifact_sha256", "library_versions", "schema_version")}
    first = tio.save_model(loaded.payload, meta, tmp_path / "a", "m.joblib")
    second = tio.save_model(loaded.payload, meta, tmp_path / "b", "m.joblib")
    assert first["artifact_sha256"] == second["artifact_sha256"] and not list(tmp_path.rglob("*.tmp"))


def test_saving_with_incomplete_metadata_is_refused(model_dir, tmp_path):
    loaded = tio.load_model(model_dir)
    with pytest.raises(ValueError, match="incomplete"):
        tio.save_model(loaded.payload, {"model_version": "x"}, tmp_path, "m.joblib")
