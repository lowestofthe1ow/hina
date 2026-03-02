"""
Preprocesses CEDAR and produces a Pandas DataFrame
Download from https://www.cedar.buffalo.edu/NIJ/data/signatures.rar
Directory structure should look like this:
.
├── full_forg/
├── full_org/
└── Readme.txt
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

TOTAL_SIGNERS = 55
TEST_SIGNERS = 5
VAL_SIGNERS = 5
DEFAULT_TEST_SIZE = 5 / 55  # 5 signers for testing, 55 - 5 = 50 for training


def cedar_df(cedar_path, random_state=339, val_fold=0):
    # --------------------------------------------------------------------------
    # (1) Read from files and generate pairs

    # Read from forgeries folder
    images_forged = glob.glob(os.path.join(cedar_path, "full_forg", "forgeries*.png"))
    images_forged = sorted(images_forged)

    # Read from originals folder
    images_original = glob.glob(os.path.join(cedar_path, "full_org", "original*.png"))
    images_original = sorted(images_original)

    forged_df = pd.DataFrame({"path": images_forged, "type": "forged"})
    forged_df["signer"] = forged_df["path"].str.extract(r"forgeries_(\d+)_").astype(int)

    original_df = pd.DataFrame({"path": images_original, "type": "original"})
    original_df["signer"] = (
        original_df["path"].str.extract(r"original_(\d+)_").astype(int)
    )

    # Combine into a single DataFrame
    cedar_df = pd.concat([original_df, forged_df], axis=0)

    # Perform a self join to get all combinations of samples for each signer
    cedar_df = pd.merge(cedar_df, cedar_df, on="signer", suffixes=("_first", "_second"))

    # Drop reflexive pairs
    cedar_df = cedar_df[cedar_df["path_first"] != cedar_df["path_second"]]

    # Drop forged-forged pairs (unused)
    cedar_df = cedar_df[
        ~((cedar_df["type_first"] == "forged") & (cedar_df["type_second"] == "forged"))
    ]

    # Temporarily a column of tuples to serve as a unique key for each pair
    cedar_df["pair"] = cedar_df[["path_first", "path_second"]].apply(
        lambda row: tuple(sorted(row)), axis=1
    )

    # Drop symmetric-duplicate pairs
    cedar_df = cedar_df.drop_duplicates(subset=["pair"], keep="first")

    # Discard temporary key (we don't need it anymore)
    cedar_df = cedar_df.drop("pair", axis=1)

    # --------------------------------------------------------------------------
    # (2) Balance the dataset. Randomly sample 552 pairs per author.

    # Separate the matching and non-matching rows
    mask = cedar_df["type_first"] == cedar_df["type_second"]
    positive = cedar_df[mask]

    # Sample 276 rows per signer from the non-matching rows
    negative = (
        cedar_df[~mask].groupby("signer").sample(n=276, random_state=random_state)
    )

    # Combine them back
    cedar_df = pd.concat([positive, negative]).reset_index(drop=True)
    print(cedar_df.info())

    # --------------------------------------------------------------------------
    # (3) Perform an 11-fold split with 5 signers each.

    rng = random.Random(random_state)
    authors = cedar_df["signer"].unique()
    authors.sort()
    rng.shuffle(authors)

    # Hold-out 11 authors for testing
    test_fold = authors[:11]
    cedar_df_test = cedar_df[cedar_df["signer"].isin(test_fold)]

    folds = np.reshape(authors[11:], (-1, 4))

    print("=" * 40)
    print("Author folds:")
    print("-" * 40)
    print(folds)

    print(f"Validation fold index: {val_fold}")
    print(f"Test fold: {test_fold}")

    # Validation set is one fold
    cedar_df_valid = cedar_df[cedar_df["signer"].isin(folds[val_fold])]

    # Other folds are for training
    excluded = list(folds[val_fold]) + list(test_fold)
    cedar_df_train = cedar_df[~cedar_df["signer"].isin(excluded)]

    print(cedar_df_train["signer"].unique())

    # --------------------------------------------------------------------------
    # (4) Calculate training set mean/stdev

    # Calculate mean and stdev of all training set images
    PIL_images = [
        # "L" is luminance (grayscale) mode
        Image.open(path).convert("L")
        for path in cedar_df_train["path_first"].unique()
    ]

    # REQUIRED: Apply pre-transforms first
    transformed_images = [TRANSFORMS_PRE(image) for image in PIL_images]

    # Convert to NumPy
    np_images = [np.array(image) for image in transformed_images]
    pixels = np.concatenate([image.flatten() for image in np_images])

    mean = np.mean(pixels)
    stdev = np.std(pixels)

    print("=" * 40)
    print("Processed CEDAR dataset.")
    print("-" * 40)
    print(f"Training: {len(cedar_df_train)} pairs")
    print(f"Testing: {len(cedar_df_test)} pairs")
    print(f"Validation: {len(cedar_df_valid)} pairs")
    print("-" * 40)
    print(f"Mean: {mean}")
    print(f"Standard deviation: {stdev}")
    print("=" * 40)

    return cedar_df_train, cedar_df_test, cedar_df_valid, mean, stdev
