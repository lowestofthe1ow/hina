import argparse
import os

import pytorch_lightning as pl
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode

from src.datasets.cedar.cedar_dataset import CEDARDataset
from src.datasets.cedar.cedar_pre import cedar_df
from src.engines.hina import HINA
from src.utils.transforms.transforms import TRANSFORMS_EVAL

parser = argparse.ArgumentParser()
parser.add_argument("--cedar-path", type=str, help="Path to CEDAR dataset folder")
parser.add_argument("--ckpt-path", type=str, help="Path to trained model .ckpt file")
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--num-workers", type=int, default=15)
args = parser.parse_args()

_, test_df, _, mean, stdev = cedar_df(args.cedar_path)

print(f"Test dataset size: {len(test_df)}")
print(f"Test fold indices: {test_df["signer"].unique()}")
# Set up dataset and data loader
test_dataset = CEDARDataset(test_df, TRANSFORMS_EVAL(stdev=stdev))
test_dataloader = DataLoader(
    test_dataset, batch_size=args.batch_size, num_workers=args.num_workers
)

model = HINA.load_from_checkpoint(args.ckpt_path)

# For loading .pth files
# TODO: Do a file extension check
# model = HINA()
# state_dict = torch.load(args.ckpt_path)
# model.load_state_dict(state_dict)

model.eval()  # TODO: Pretty sure Trainer.test() sets this already
trainer = pl.Trainer()
test_results = trainer.test(model, test_dataloader)
print(test_results)
