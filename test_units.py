"""Unit tests. IDs match the Unit Testing table in the LLD.  Run:  pytest -v"""
import json

import numpy as np
import pytest

from conftest import N_CLASSES, image_bytes
from src.config import ConfigError, load_config
from src.data import load_attribute_matrix, load_class_names, load_image_table
from src.metrics import most_confused_pairs, top_k_accuracy
from src.predict import BirdPredictor, format_top_k
from src.validate import ValidationError, validate_image


# --- validate_image ---------------------------------------------------------
def test_ut01_valid_jpg_accepted(cfg):
    img = validate_image("bird.jpg", image_bytes(), cfg)
    assert img.mode == "RGB"


def test_ut02_wrong_extension_rejected(cfg):
    with pytest.raises(ValidationError, match="Unsupported file type"):
        validate_image("bird.gif", image_bytes("GIF"), cfg)


def test_ut03_file_too_large_rejected(cfg):
    cfg["max_upload_mb"] = 1
    with pytest.raises(ValidationError, match="larger than 1 MB"):
        validate_image("bird.jpg", b"\xff" * (1024 * 1024 + 1), cfg)


def test_ut04_fake_image_rejected(cfg):
    with pytest.raises(ValidationError, match="not a valid image"):
        validate_image("bird.jpg", b"this is not an image", cfg)


def test_ut05_renamed_gif_rejected(cfg):
    with pytest.raises(ValidationError, match="not an allowed image type"):
        validate_image("bird.jpg", image_bytes("GIF"), cfg)


def test_ut06_tiny_image_rejected(cfg):
    with pytest.raises(ValidationError, match="too small"):
        validate_image("bird.png", image_bytes("PNG", size=(20, 20)), cfg)


def test_ut07_empty_file_rejected(cfg):
    with pytest.raises(ValidationError, match="empty"):
        validate_image("bird.jpg", b"", cfg)


# --- config -----------------------------------------------------------------
def test_ut08_config_out_of_range(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"learning_rate": 5}))
    with pytest.raises(ConfigError, match="learning_rate"):
        load_config(p)


def test_ut09_config_defaults_when_missing():
    cfg = load_config("missing.json")
    assert cfg["image_size"] == 224 and cfg["top_k"] == 3


# --- data loading -----------------------------------------------------------
def test_ut10_load_tables(fake_cub):
    d, _ = fake_cub
    t = load_image_table(d)
    assert len(t) == N_CLASSES * 10
    assert t["label"].min() == 0 and t["label"].max() == N_CLASSES - 1
    assert load_class_names(d)[0] == "Fake Bird 1"


def test_ut11_attribute_matrix_shape_and_malformed_line(fake_cub):
    d, _ = fake_cub
    ids = load_image_table(d)["image_id"].tolist()
    X = load_attribute_matrix(d, ids)
    assert X.shape == (len(ids), 312)
    assert set(np.unique(X)) <= {0, 1}


# --- metrics / output format ------------------------------------------------
def test_ut12_top_k_accuracy():
    probs = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2]])
    y = np.array([2, 0])
    assert top_k_accuracy(probs, y, 1) == 0.5
    assert top_k_accuracy(probs, y, 2) == 1.0


def test_ut13_format_top3_sorted_and_in_range():
    probs = np.array([0.05, 0.6, 0.1, 0.25])
    out = format_top_k(probs, ["a", "b", "c", "d"], 3)
    assert [r["species"] for r in out] == ["b", "d", "c"]
    assert all(0 <= r["confidence"] <= 1 for r in out)


def test_ut14_most_confused_pairs():
    pairs = most_confused_pairs([0, 0, 0, 1], [1, 1, 0, 1], ["A", "B"])
    assert pairs[0] == ("A", "B", 2)


def test_ut15_predict_empty_input_no_crash():
    assert BirdPredictor(config_path="missing.json").predict_images([]) == []


# --- end to end: random forest on fake data ---------------------------------
def test_ut16_random_forest_trains_and_saves(fake_cub):
    from src.train_rf import main
    _, cfg_path = fake_cub
    report = main(str(cfg_path))
    assert report["top1_accuracy"] > 0.8  # attributes are very informative on fake data
    assert len(report["per_species_accuracy"]) == N_CLASSES
