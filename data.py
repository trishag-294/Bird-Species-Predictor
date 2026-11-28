"""Read the CUB-200-2011 text files into tables.

Expected layout (as extracted from CUB_200_2011.tgz):
    data/CUB_200_2011/
        images/                        200 folders of .jpg
        images.txt                     <image_id> <relative_path>
        classes.txt                    <class_id> <class_name>
        image_class_labels.txt         <image_id> <class_id>
        train_test_split.txt           <image_id> <is_training_image>
        attributes/image_attribute_labels.txt
                                       <image_id> <attribute_id> <is_present> <certainty> <time>
"""
from pathlib import Path

import numpy as np
import pandas as pd

NUM_ATTRIBUTES = 312


def _read_pairs(path, names):
    return pd.read_csv(path, sep=" ", header=None, names=names)


def load_image_table(data_dir):
    """One row per image: image_id, path, label (0-based), is_train."""
    d = Path(data_dir)
    images = _read_pairs(d / "images.txt", ["image_id", "path"])
    labels = _read_pairs(d / "image_class_labels.txt", ["image_id", "class_id"])
    split = _read_pairs(d / "train_test_split.txt", ["image_id", "is_train"])
    df = images.merge(labels, on="image_id").merge(split, on="image_id")
    df["label"] = df["class_id"] - 1  # 0-based for sklearn / torch
    df["is_train"] = df["is_train"].astype(bool)
    return df.sort_values("image_id").reset_index(drop=True)


def load_class_names(data_dir):
    """List of readable names, index = label. '001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    classes = _read_pairs(Path(data_dir) / "classes.txt", ["class_id", "name"])
    classes = classes.sort_values("class_id")
    return [n.split(".", 1)[-1].replace("_", " ") for n in classes["name"]]


def load_attribute_matrix(data_dir, image_ids):
    """Return an (n_images, 312) 0/1 matrix in the order of image_ids.

    A few lines in the official file have extra spaces, so we parse by hand
    and keep only the first three fields.
    """
    path = Path(data_dir) / "attributes" / "image_attribute_labels.txt"
    index = {img_id: i for i, img_id in enumerate(image_ids)}
    X = np.zeros((len(image_ids), NUM_ATTRIBUTES), dtype=np.uint8)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue  # skip blank / broken lines
            img_id, attr_id, present = int(parts[0]), int(parts[1]), int(parts[2])
            row = index.get(img_id)
            if row is not None and 1 <= attr_id <= NUM_ATTRIBUTES:
                X[row, attr_id - 1] = present
    return X
