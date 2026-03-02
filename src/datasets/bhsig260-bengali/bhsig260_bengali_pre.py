"""
Preprocesses BHSIG260-Bengali and produces a Pandas DataFrame
Download from https://drive.google.com/file/d/0B29vNACcjvzVc1RfVkg5dUh2b1E/view?resourcekey=0-MUNnTzBi4h_VE0J84NDF3Q
Directory structure should look like this:
.
├── Bengali_pairs.txt
├── list.forgery
└── list.genuine
└── 001/
└── 002/
...
└── 100/
"""

import argparse
import glob
import os
import random

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from src.utils.transforms.transforms import TRANSFORMS_PRE

TOTAL_SIGNERS = 100
TEST_SIGNERS = 20
VAL_SIGNERS = 8
DEFAULT_TEST_SIZE = 20 / 80  # 20 signers for testing, 100 - 20 = 80 for training


def bhsig_bengali_df(bhsig260_bengali_path, random_state=339, val_fold=0):
    # --------------------------------------------------------------------------
    # (1) Read from files and generate pairs

    # Read from 001-100 folder
    images_forged = glob.glob(os.path.join(bhsig260_bengali_path, "[0-9][0-9][0-9]", "B-S-*-F-*.tif"))
    images_forged = sorted(images_forged)

    # Read from 001-100 folder
    images_original = glob.glob(os.path.join(bhsig260_bengali_path, "[0-9][0-9][0-9]", "B-S-*-G-*.tif"))
    images_original = sorted(images_original)

    forged_df = pd.DataFrame({"path": images_forged, "type": "forged"})
    forged_df["signer"] = forged_df["path"].str.extract(r"B-S-(\d+)-").astype(int)

    original_df = pd.DataFrame({"path": images_original, "type": "original"})
    original_df["signer"] = (
        original_df["path"].str.extract(r"B-S-(\d+)-").astype(int)
    )

    # Combine into a single DataFrame
    bhsig_bengali_df = pd.concat([original_df, forged_df], axis=0)

    # Perform a self join to get all combinations of samples for each signer
    bhsig_bengali_df = pd.merge(bhsig_bengali_df, bhsig_bengali_df, on="signer", suffixes=("_first", "_second"))

    # Drop reflexive pairs
    bhsig_bengali_df = bhsig_bengali_df[bhsig_bengali_df["path_first"] != bhsig_bengali_df["path_second"]]

    # Drop forged-forged pairs (unused)
    bhsig_bengali_df = bhsig_bengali_df[
        ~((bhsig_bengali_df["type_first"] == "forged") & (bhsig_bengali_df["type_second"] == "forged"))
    ]

    # Temporarily a column of tuples to serve as a unique key for each pair
    bhsig_bengali_df["pair"] = bhsig_bengali_df[["path_first", "path_second"]].apply(
        lambda row: tuple(sorted(row)), axis=1
    )

    # Drop symmetric-duplicate pairs
    bhsig_bengali_df = bhsig_bengali_df.drop_duplicates(subset=["pair"], keep="first")

    # Discard temporary key (we don't need it anymore)
    bhsig_bengali_df = bhsig_bengali_df.drop("pair", axis=1)

    # --------------------------------------------------------------------------
    # (2) Balance the dataset. Randomly sample 552 pairs per author.

    # Separate the matching and non-matching rows
    mask = bhsig_bengali_df["type_first"] == bhsig_bengali_df["type_second"]
    positive = bhsig_bengali_df[mask]

    # Sample 276 rows per signer from the non-matching rows
    negative = (
        bhsig_bengali_df[~mask].groupby("signer").sample(n=276, random_state=random_state)
    )

    # Combine them back
    bhsig_bengali_df = pd.concat([positive, negative]).reset_index(drop=True)
    print(bhsig_bengali_df.info())

    # --------------------------------------------------------------------------
    # (3) Perform an 11-fold split with 5 signers each.

    rng = random.Random(random_state)
    authors = bhsig_bengali_df["signer"].unique()
    authors.sort()
    rng.shuffle(authors)

    # Hold-out 20 authors for testing
    test_fold = authors[:20]
    bhsig_bengali_df_test = bhsig_bengali_df[bhsig_bengali_df["signer"].isin(test_fold)]

    folds = np.reshape(authors[20:], (-1, 4))

    print("=" * 40)
    print("Author folds:")
    print("-" * 40)
    print(folds)

    print(f"Validation fold index: {val_fold}")
    print(f"Test fold: {test_fold}")

    # Validation set is one fold
    bhsig_bengali_df_valid = bhsig_bengali_df[bhsig_bengali_df["signer"].isin(folds[val_fold])]

    # Other folds are for training
    excluded = list(folds[val_fold]) + list(test_fold)
    bhsig_bengali_df_train = bhsig_bengali_df[~bhsig_bengali_df["signer"].isin(excluded)]

    print(bhsig_bengali_df_train["signer"].unique())

    # --------------------------------------------------------------------------
    # (4) Calculate training set mean/stdev

    # Calculate mean and stdev of all training set images
    PIL_images = [
        # "L" is luminance (grayscale) mode
        Image.open(path).convert("L")
        for path in bhsig_bengali_df_train["path_first"].unique()
    ]

    # REQUIRED: Apply pre-transforms first
    transformed_images = [TRANSFORMS_PRE(image) for image in PIL_images]

    # Convert to NumPy
    np_images = [np.array(image) for image in transformed_images]
    pixels = np.concatenate([image.flatten() for image in np_images])

    mean = np.mean(pixels)
    stdev = np.std(pixels)

    print("=" * 40)
    print("Processed BHSIG260-Bengali dataset.")
    print("-" * 40)
    print(f"Training: {len(bhsig_bengali_df_train)} pairs")
    print(f"Testing: {len(bhsig_bengali_df_test)} pairs")
    print(f"Validation: {len(bhsig_bengali_df_valid)} pairs")
    print("-" * 40)
    print(f"Mean: {mean}")
    print(f"Standard deviation: {stdev}")
    print("=" * 40)

    return bhsig_bengali_df_train, bhsig_bengali_df_test, bhsig_bengali_df_valid, mean, stdev