from __future__ import annotations

import numpy as np
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from chemprop import data, featurizers, nn
from chemprop.models import MPNN


class ChempropPredictor:
    """3-output Chemprop MPNN predictor (docking score, SA, QED).

    Trained from scratch on the offline dataset each self-improvement round.
    Predictions are returned in z-score normalized space (same scale the model
    was trained in). Use ``inverse_transform`` to recover original units.
    """

    def __init__(
        self,
        max_epochs: int = 30,
        batch_size: int = 64,
        val_split: float = 0.1,
        patience: int = 5,
    ) -> None:
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.val_split = val_split
        self.patience = patience
        self._model: MPNN | None = None
        self._scaler: StandardScaler | None = None
        self._featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    def train(self, sequences: list[str], targets: np.ndarray) -> None:
        """Build and train a 3-output MPNN from scratch.

        Parameters
        ----------
        sequences : list[str]
            SMILES strings.
        targets : np.ndarray, shape [N, 3]
            Raw (unscaled) targets: [docking_score, sa, qed].
        """
        targets = np.array(targets, dtype=float)
        assert targets.ndim == 2 and targets.shape[1] == 3, (
            f"Expected [N, 3] targets, got {targets.shape}"
        )

        train_smiles, val_smiles, train_targets, val_targets = train_test_split(
            sequences, targets, test_size=self.val_split, random_state=42
        )

        train_datapoints = _make_datapoints(train_smiles, train_targets)
        val_datapoints = _make_datapoints(val_smiles, val_targets)
        logger.info(
            f"ChempropPredictor: {len(train_datapoints)} train, "
            f"{len(val_datapoints)} val molecules"
        )

        train_dataset = data.MoleculeDataset(train_datapoints, self._featurizer)
        val_dataset = data.MoleculeDataset(val_datapoints, self._featurizer)

        scaler = StandardScaler().fit(train_dataset.Y)
        self._scaler = scaler
        train_dataset.normalize_targets(scaler)
        val_dataset.normalize_targets(scaler)

        train_loader = data.build_dataloader(
            train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4
        )
        val_loader = data.build_dataloader(
            val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4
        )

        mp = nn.BondMessagePassing()
        agg = nn.MeanAggregation()
        output_transform = nn.UnscaleTransform.from_standard_scaler(scaler)
        ffn = nn.RegressionFFN(
            input_dim=mp.output_dim, n_tasks=3, output_transform=output_transform
        )
        self._model = MPNN(message_passing=mp, agg=agg, predictor=ffn)

        trainer = pl.Trainer(
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=True,
            accelerator="auto",
            devices=1,
            max_epochs=self.max_epochs,
            callbacks=[
                EarlyStopping(monitor="val_loss", patience=self.patience, mode="min")
            ],
        )
        trainer.fit(self._model, train_loader, val_loader)
        self._model.eval()

    @torch.no_grad()
    def predict(self, smiles: list[str]) -> np.ndarray:
        """Return [N, 3] predictions in original scale. Invalid SMILES get zeros.

        Parameters
        ----------
        smiles : list[str]

        Returns
        -------
        np.ndarray, shape [N, 3]
            Predictions for [docking_score, sa, qed] in original scale.
        """
        if self._model is None:
            raise RuntimeError("ChempropPredictor must be trained before predict().")

        datapoints, valid_idx = [], []
        for i, smi in enumerate(smiles):
            try:
                dp = data.MoleculeDatapoint.from_smi(smi, [0.0] * 3)
                if dp is not None:
                    datapoints.append(dp)
                    valid_idx.append(i)
            except Exception:
                continue

        result = np.zeros((len(smiles), 3), dtype=float)
        if not datapoints:
            return result

        dataset = data.MoleculeDataset(datapoints, self._featurizer)
        pred_batch_size = min(self.batch_size, len(datapoints))
        loader = data.build_dataloader(
            dataset, batch_size=pred_batch_size, shuffle=False, num_workers=0, drop_last=False
        )

        preds: list[np.ndarray] = []
        for batch in loader:
            bmg, V_d, X_d = _unpack_batch(batch)
            pred = self._model(bmg, V_d, X_d)
            preds.append(pred.detach().cpu().float().numpy())

        if not preds:
            return result
        valid_preds = np.concatenate(preds, axis=0)  # [n_valid, 3]
        for out_i, in_i in enumerate(valid_idx):
            result[in_i] = valid_preds[out_i]
        return result

    def predict_zscore(self, smiles: list[str]) -> np.ndarray:
        """Return [N, 3] predictions in z-score normalized space."""
        if self._scaler is None:
            raise RuntimeError("ChempropPredictor must be trained before predict_zscore().")
        return self._scaler.transform(self.predict(smiles))

    def evaluate(
        self, sequences: list[str], targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (y_pred [N, 3], y_true [N, 3]) in original scale."""
        y_pred = self.predict(sequences)
        y_true = np.array(targets, dtype=float)
        return y_pred, y_true


def _make_datapoints(
    smiles: list[str], targets: np.ndarray
) -> list[data.MoleculeDatapoint]:
    datapoints = []
    for smi, target in zip(smiles, targets):
        try:
            dp = data.MoleculeDatapoint.from_smi(smi, target.tolist())
            if dp is not None:
                datapoints.append(dp)
        except Exception:
            continue
    return datapoints


def _unpack_batch(batch) -> tuple:
    """Unpack a Chemprop dataloader batch into (bmg, V_d, X_d)."""
    if isinstance(batch, (tuple, list)) and len(batch) >= 3:
        return batch[0], batch[1], batch[2]
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return batch[0], batch[1], None
    return batch, None, None
