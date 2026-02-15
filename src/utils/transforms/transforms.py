import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
import torchvision.transforms.v2 as transforms_v2
from PIL import Image
from torchvision.transforms import InterpolationMode

from src.utils.transforms.crop_to_bounding_box import CropToBoundingBox
from src.utils.transforms.otsu_binarize import OtsuBinarize

"""
TODO: Add a random affine transform somewhere?
transforms.RandomAffine(
    degrees=10,
    scale=(0.9, 1.1),
    interpolation=InterpolationMode.BILINEAR,
    fill=0,
),
"""


def adjustGamma(img):
    """Performs a gamma adjustment on an image. Used as a lambda transform."""
    # TODO: Look into this, gamma of 2.5 is guesswork
    return F.adjust_gamma(img, 2.5)


# Required transform during dataset pre-processing
TRANSFORMS_PRE = transforms.Compose(
    [
        transforms.RandomInvert(p=1.0),
        transforms.Lambda(adjustGamma),
        transforms.ToTensor(),
        OtsuBinarize(),
        CropToBoundingBox(),
        transforms.Resize([155, 220], interpolation=InterpolationMode.NEAREST),
    ]
)


def TRANSFORMS_TRAIN(stdev):
    """Returns the transforms required during training"""
    return transforms.Compose(
        [
            transforms.RandomInvert(p=1.0),
            transforms.Lambda(adjustGamma),
            transforms.RandomPerspective(),
            transforms.ToTensor(),
            OtsuBinarize(),
            CropToBoundingBox(),
            transforms.Resize([155, 220], interpolation=InterpolationMode.NEAREST),
            # Divide by stdev but don't subtract by a mean value
            transforms.Normalize(mean=0, std=stdev),
        ]
    )


def TRANSFORMS_EVAL(stdev):
    """Returns the transforms required during evaluation (testing/validation)"""
    return transforms.Compose(
        [
            transforms.RandomInvert(p=1.0),
            transforms.Lambda(adjustGamma),
            transforms.ToTensor(),
            OtsuBinarize(),
            CropToBoundingBox(),
            transforms.Resize([155, 220], interpolation=InterpolationMode.NEAREST),
            # Divide by stdev but don't subtract by a mean value
            transforms.Normalize(mean=0, std=stdev),
        ]
    )
