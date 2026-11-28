"""Step 1: Random forest on the 312 yes/no attributes.

Run:  python -m src.train_rf
Saves models/rf_attributes.joblib and reports/rf_metrics.json
"""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier

from src.config import load_config
from src.data import load_attribute_matrix, load_class_names, load_image_table
from src.metrics import build_report


def main(config_path="config.json"):
    cfg = load_config(config_path)
    table = load_image_table(cfg["data_dir"])
    names = load_class_names(cfg["data_dir"])
    X = load_attribute_matrix(cfg["data_dir"], table["image_id"].tolist())
    y = table["label"].to_numpy()
    train, test = table["is_train"].to_numpy(), ~table["is_train"].to_numpy()
    print(f"Train: {train.sum()} images, Test: {test.sum()} images, {X.shape[1]} attributes")

    rf = RandomForestClassifier(
        n_estimators=cfg["rf_n_estimators"],
        max_depth=cfg["rf_max_depth"],
        n_jobs=-1,
        random_state=cfg["seed"],
    )
    rf.fit(X[train], y[train])

    # predict_proba only has columns for classes seen in training; CUB has all 200 in train
    probs = rf.predict_proba(X[test])
    report = build_report(probs, y[test], names)
    report["model"] = "RandomForest on attributes"

    Path(cfg["model_dir"]).mkdir(exist_ok=True)
    Path(cfg["report_dir"]).mkdir(exist_ok=True)
    joblib.dump({"model": rf, "class_names": names}, Path(cfg["model_dir"]) / "rf_attributes.joblib")
    with open(Path(cfg["report_dir"]) / "rf_metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Top-1: {report['top1_accuracy']:.3f}  Top-5: {report['top5_accuracy']:.3f}")
    print("Most confused:", report["most_confused_pairs"][:5])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    main(ap.parse_args().config)
