import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import torchmetrics
from torchmetrics.classification import MulticlassAccuracy

from src.engines.hina_cnn import HINACNN

MARGIN = 1.2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01  # 5e-4
MOMENTUM = 0.9
FUZZY = 1e-8
GAMMA = 0.1


# See https://github.com/VinhLoiIT/signet-pytorch/blob/master/model.py
# Based on Eq. 1 of SigNet paper (https://arxiv.org/pdf/1707.02131)
# Values for α and β are not mentioned, so we use 1
def contrastive_loss(output1, output2, y):
    euclidean_distance = F.pairwise_distance(output1, output2)
    contrastive_loss = 0.5 * y * euclidean_distance**2 + 0.5 * (1 - y) * (
        torch.max(torch.zeros_like(euclidean_distance), MARGIN - euclidean_distance)
        ** 2
    )
    contrastive_loss = torch.mean(contrastive_loss, dtype=torch.float)

    return contrastive_loss, euclidean_distance


class HINA(pl.LightningModule):
    def __init__(
        self,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
    ):
        super().__init__()

        # "Branch" CNN of the Siamese network
        self.cnn = HINACNN()

        self.accuracy = MulticlassAccuracy(num_classes=2, average="macro")

        self.save_hyperparameters()

    def forward(self, x1, x2):
        y1 = self.cnn(x1)
        y2 = self.cnn(x2)
        return y1, y2

    def training_step(self, batch, batch_idx):
        x1, x2, y = batch
        output1, output2 = self(x1, x2)
        loss, _ = contrastive_loss(output1, output2, y)

        # Log training loss
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        x1, x2, y = batch
        output1, output2 = self(x1, x2)
        loss, distance = contrastive_loss(output1, output2, y)

        preds = torch.tensor([1 if d < 0.5 else 0 for d in distance])
        acc = self.accuracy(preds.to("cuda"), y)

        self.log(
            "val_acc",
            self.accuracy,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        # Log validation loss
        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        return loss

    def test_step(self, batch, batch_idx):
        x1, x2, y = batch
        output1, output2 = self(x1, x2)

        loss, distance = contrastive_loss(output1, output2, y)

        preds = torch.tensor([1 if d < 0.5 else 0 for d in distance])
        acc = self.accuracy(preds.to("cuda"), y)

        self.log(
            "test_acc",
            self.accuracy,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        self.log(
            "test_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        return loss

    def configure_optimizers(self):
        """
        optimizer = torch.optim.RMSprop(
            self.cnn.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
            momentum=self.hparams.momentum,
            eps=FUZZY,
        )
        """

        # """ Enable to use AdamW optimizer
        optimizer = torch.optim.AdamW(
            self.cnn.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
            eps=FUZZY,
        )
        # """

        """
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=3,
        )
        """

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6,  # The floor LR (don't let it hit absolute zero)
        )

        """ Enable to use multi-step LR
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[14, 18],
            gamma=0.1,  # Divide by 10
        )
        """

        # return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",  # Updates every epoch
                "frequency": 1,
            },
        }
