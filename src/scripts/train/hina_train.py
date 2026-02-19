import argparse
import os
from datetime import datetime

import pytorch_lightning as pl
import torch
import torchvision.transforms as transforms
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import InterpolationMode

from src.datasets.cedar.cedar_dataset import CEDARDataset
from src.datasets.cedar.cedar_pre import cedar_df
from src.engines.hina import HINA
from src.utils.transforms.transforms import TRANSFORMS_EVAL, TRANSFORMS_TRAIN

# TODO: Clean up imports

parser = argparse.ArgumentParser()
parser.add_argument("--cedar-path", type=str, help="Path to CEDAR dataset folder")
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--num-workers", type=int, default=15)
parser.add_argument("--epochs", type=int, default=20)
args = parser.parse_args()

# We don't use the mean, so we just ignore the return values for now
train_df, _, valid_df, _, stdev = cedar_df(args.cedar_path)

train_dataset = CEDARDataset(train_df, TRANSFORMS_TRAIN(stdev=stdev))
val_dataset = CEDARDataset(valid_df, TRANSFORMS_EVAL(stdev=stdev))

# Set up data loaders
train_dataloader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    num_workers=args.num_workers,
    shuffle=True,
)
val_dataloader = DataLoader(
    val_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False
)

model = HINA()

# Set up checkpointing and TensorBoard logging
dir = f"checkpoints/{datetime.now().strftime("%Y-%m-%d_%H:%M:%S")}"
os.makedirs(dir, exist_ok=True)
logger = TensorBoardLogger("tb_logs", name="hina")

# Use when using early stopping
# TODO: patience=6 is arbitrary
early_stop_callback = EarlyStopping(monitor="val_loss", patience=15, mode="min")

checkpoint_callback = ModelCheckpoint(
    dirpath=dir,  # Directory to save checkpoints
    filename="hina-{epoch:02d}-{val_loss:.2f}",  # Custom filename pattern
    monitor="val_loss",  # Metric to monitor for saving the best model
    mode="min",  # Save when the monitored metric is minimized
    save_top_k=3,  # Keep only the best 'k' checkpoints
)

trainer = pl.Trainer(
    default_root_dir="checkpoints",
    logger=logger,
    min_epochs=0,
    max_epochs=100,
    callbacks=[checkpoint_callback, early_stop_callback],
)

trainer.fit(
    model,
    train_dataloader,
    val_dataloader,
)
