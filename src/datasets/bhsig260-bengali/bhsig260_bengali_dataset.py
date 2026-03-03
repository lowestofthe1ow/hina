"""Contains the PyTorch Dataset for BHSig260 Bengali"""

import argparse

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from src.utils.transforms.transforms import TRANSFORMS_TRAIN


class BHSig260BengaliDataset(Dataset):
    """BHSig260 Bengali signatures dataset"""

    def __init__(self, bhsig_bengali_df, transform):
        self.transform = transform
        self.bhsig_bengali_df = bhsig_bengali_df

    def __len__(self):
        return len(self.bhsig_bengali_df)

    def __getitem__(self, idx):
        data = self.bhsig_bengali_df.iloc[idx]
        x1 = self.transform(Image.open(data.path_first).convert("L"))
        x2 = self.transform(Image.open(data.path_second).convert("L"))

        """
        Uncomment to show image output
        torch.set_printoptions(profile="full")
        print(x1)
        F.to_pil_image(x1 / torch.max(x1)).show()
        quit()
        """

        if data.type_first == "original" and data.type_second == "original":
            return x1, x2, 1
        elif data.type_first == "forged" and data.type_second == "original":
            return x1, x2, 0
        elif data.type_first == "original" and data.type_second == "forged":
            return x1, x2, 0
