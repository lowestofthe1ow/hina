"""
Preprocesses BHSIG260-Hindi and produces a Pandas DataFrame
Download from https://drive.google.com/file/d/0B29vNACcjvzVc1RfVkg5dUh2b1E/view?resourcekey=0-MUNnTzBi4h_VE0J84NDF3Q
Directory structure should look like this:
.
├── Hindi_pairs.txt
├── list.forgery
└── list.genuine
└── 001/
└── 002/
...
└── 160/

NOTE: Folder 123 has encoding error. Genuine samples are mislabelled as 124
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

TOTAL_SIGNERS = 160
TEST_SIGNERS = 32
VAL_SIGNERS = 8
DEFAULT_TEST_SIZE = 32 / 128  # 20 signers for testing, 100 - 20 = 80 for training


def bhsig_hindi_df(bhsig260_hindi_path, random_state=339, val_fold=0):
    # --------------------------------------------------------------------------
    # (1) Read from files and generate pairs

    # Read from 001-160 folder
    images_forged = glob.glob(os.path.join(bhsig260_hindi_path, "[0-9][0-9][0-9]", "H-S-*-F-*.tif"))
    images_forged = sorted(images_forged)

    # Read from 001-160 folder
    images_original = glob.glob(os.path.join(bhsig260_hindi_path, "[0-9][0-9][0-9]", "H-S-*-G-*.tif"))
    images_original = sorted(images_original)

    forged_df = pd.DataFrame({"path": images_forged, "type": "forged"})
    forged_df["signer"] = forged_df["path"].str.extract(r"H-S-(\d+)-").astype(int)

    original_df = pd.DataFrame({"path": images_original, "type": "original"})
    original_df["signer"] = (
        original_df["path"].str.extract(r"H-S-(\d+)-").astype(int)
    )

    # Combine into a single DataFrame
    bhsig_hindi_df = pd.concat([original_df, forged_df], axis=0)

    # Perform a self join to get all combinations of samples for each signer
    bhsig_hindi_df = pd.merge(bhsig_hindi_df, bhsig_hindi_df, on="signer", suffixes=("_first", "_second"))

    # Drop reflexive pairs
    bhsig_hindi_df = bhsig_hindi_df[bhsig_hindi_df["path_first"] != bhsig_hindi_df["path_second"]]

    # Drop forged-forged pairs (unused)
    bhsig_hindi_df = bhsig_hindi_df[
        ~((bhsig_hindi_df["type_first"] == "forged") & (bhsig_hindi_df["type_second"] == "forged"))
    ]

    # Temporarily a column of tuples to serve as a unique key for each pair
    bhsig_hindi_df["pair"] = bhsig_hindi_df[["path_first", "path_second"]].apply(
        lambda row: tuple(sorted(row)), axis=1
    )

    # Drop symmetric-duplicate pairs
    bhsig_hindi_df = bhsig_hindi_df.drop_duplicates(subset=["pair"], keep="first")

    # Discard temporary key (we don't need it anymore)
    bhsig_hindi_df = bhsig_hindi_df.drop("pair", axis=1)

    # --------------------------------------------------------------------------
    # (2) Balance the dataset. Randomly sample 552 pairs per author.

    # Separate the matching and non-matching rows
    mask = bhsig_hindi_df["type_first"] == bhsig_hindi_df["type_second"]
    positive = bhsig_hindi_df[mask]

    # Sample 276 rows per signer from the non-matching rows
    negative = (
        bhsig_hindi_df[~mask].groupby("signer").sample(n=276, random_state=random_state)
    )

    # Combine them back
    bhsig_hindi_df = pd.concat([positive, negative]).reset_index(drop=True)
    print(bhsig_hindi_df.info())

    # --------------------------------------------------------------------------
    # (3) Perform an 11-fold split with 5 signers each.

    rng = random.Random(random_state)
    authors = bhsig_hindi_df["signer"].unique()
    authors.sort()
    rng.shuffle(authors)

    # Hold-out 32 authors for testing
    test_fold = authors[:32]
    bhsig_hindi_df_test = bhsig_hindi_df[bhsig_hindi_df["signer"].isin(test_fold)]

    folds = np.reshape(authors[32:], (-1, 4))

    print("=" * 40)
    print("Author folds:")
    print("-" * 40)
    print(folds)

    print(f"Validation fold index: {val_fold}")
    print(f"Test fold: {test_fold}")

    # Validation set is one fold
    bhsig_hindi_df_valid = bhsig_hindi_df[bhsig_hindi_df["signer"].isin(folds[val_fold])]

    # Other folds are for training
    excluded = list(folds[val_fold]) + list(test_fold)
    bhsig_hindi_df_train = bhsig_hindi_df[~bhsig_hindi_df["signer"].isin(excluded)]

    print(bhsig_hindi_df_train["signer"].unique())

    # --------------------------------------------------------------------------
    # (4) Calculate training set mean/stdev

    # Calculate mean and stdev of all training set images
    PIL_images = [
        # "L" is luminance (grayscale) mode
        Image.open(path).convert("L")
        for path in bhsig_hindi_df_train["path_first"].unique()
    ]

    # REQUIRED: Apply pre-transforms first
    transformed_images = [TRANSFORMS_PRE(image) for image in PIL_images]

    # Convert to NumPy
    np_images = [np.array(image) for image in transformed_images]
    pixels = np.concatenate([image.flatten() for image in np_images])

    mean = np.mean(pixels)
    stdev = np.std(pixels)

    print("=" * 40)
    print("Processed BHSIG260-Hindi dataset.")
    print("-" * 40)
    print(f"Training: {len(bhsig_hindi_df_train)} pairs")
    print(f"Testing: {len(bhsig_hindi_df_test)} pairs")
    print(f"Validation: {len(bhsig_hindi_df_valid)} pairs")
    print("-" * 40)
    print(f"Mean: {mean}")
    print(f"Standard deviation: {stdev}")
    print("=" * 40)

    return bhsig_hindi_df_train, bhsig_hindi_df_test, bhsig_hindi_df_valid, mean, stdev