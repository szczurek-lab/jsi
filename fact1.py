# Point to your downloaded subfolder (or cache directory)
# If you downloaded it via huggingface_hub, you can use hf_hub_download or a local path:
from huggingface_hub import snapshot_download
from pytoda.smiles import SMILESLanguage

model_dir = snapshot_download(repo_id="Zaeus/FACT", allow_patterns="FACT_FG_only_model/*")
vocab_path = f"{model_dir}/FACT_FG_only_model/vocab.json"

# Initialize the Pytoda SMILES language tokenizer
smiles_language = SMILESLanguage(vocab_file=vocab_path)

import gc
import os
import random
import tempfile

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

# ============================================================
# 0. Reproducibility / performance settings
# ============================================================

SEED = 42


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For maximum reproducibility:
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    # Usually faster for fixed-size Transformer inputs:
    torch.backends.cudnn.benchmark = True


seed_everything(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")

    # TF32 can speed up matmul on Ampere+ GPUs.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Use BF16 if supported.
    USE_BF16 = torch.cuda.is_bf16_supported()
else:
    USE_BF16 = False

print(f"Device: {DEVICE}")
print(f"Using BF16: {USE_BF16}")


# ============================================================
# 1. Configuration
# ============================================================

REPO_ID = "Zaeus/FACT"
SUBFOLDER = "FACT_FG_only_model"

MAX_LENGTH = 512

NUM_HPO_TRIALS = 20
HPO_EPOCHS = 10

NUM_REPEATS = 3
K_FOLDS = 5
FINAL_EPOCHS = 15

PATIENCE = 3

NUM_WORKERS = min(4, os.cpu_count() or 1)

# Change to True if you want HPO to freeze FACT.
FREEZE_ENCODER_DURING_HPO = False

# For final training we normally fine-tune the full model.
FREEZE_ENCODER_DURING_FINAL = False

# If True, model weights are checkpointed to a temporary file
USE_DISK_CHECKPOINT = True


# ============================================================
# 2. Labels (ESOL specific)
# ============================================================

# This matches the standard target column for the ESOL dataset in MoleculeNet
label_cols = ["label"]

NUM_LABELS = len(label_cols)


# ============================================================
# 3. Model
# ============================================================


class FactForRegression(nn.Module):
    def __init__(self, repo_id, subfolder, num_labels):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(repo_id, subfolder=subfolder, trust_remote_code=True)

        hidden_size = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(self, input_ids, attention_mask=None):

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        cls_rep = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(cls_rep)

        return logits


# ============================================================
# 4. Tokenization cache
# ============================================================


class SMILESTokenCache:
    def __init__(
        self,
        smiles_language,
        max_length=512,
    ):
        self.smiles_language = smiles_language
        self.max_length = max_length

        self.pad_token_idx = getattr(smiles_language, "padding_index", 0)

        self.cache = {}

    def tokenize_one(self, smiles):
        smiles = str(smiles)
        if smiles in self.cache:
            return self.cache[smiles]

        tokens = self.smiles_language.smiles_to_token_indexes(smiles)
        tokens = tokens[: self.max_length]

        mask = [1] * len(tokens)
        padding = self.max_length - len(tokens)

        if padding > 0:
            tokens = tokens + [self.pad_token_idx] * padding
            mask = mask + [0] * padding

        input_ids = torch.tensor(tokens, dtype=torch.long)
        attention_mask = torch.tensor(mask, dtype=torch.long)

        self.cache[smiles] = (input_ids, attention_mask)
        return input_ids, attention_mask

    def encode_dataframe(self, df):
        input_ids = []
        attention_masks = []

        for smiles in df["SMILES"]:
            ids, mask = self.tokenize_one(smiles)
            input_ids.append(ids)
            attention_masks.append(mask)

        input_ids = torch.stack(input_ids)
        attention_masks = torch.stack(attention_masks)

        return input_ids, attention_masks


# ============================================================
# 5. Fast Dataset
# ============================================================


class SmilesTensorDataset(Dataset):
    def __init__(self, input_ids, attention_masks, labels):
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        self.labels = labels

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_masks[idx],
            "labels": self.labels[idx],
        }


# ============================================================
# 6. Convert dataframe -> tensors
# ============================================================


def dataframe_to_tensors(df, token_cache, label_cols):
    input_ids, attention_masks = token_cache.encode_dataframe(df)

    labels_array = df[label_cols].fillna(-100).values.astype(np.float32)

    labels = torch.tensor(labels_array, dtype=torch.float32)

    return input_ids, attention_masks, labels


# ============================================================
# 7. DataLoader
# ============================================================


def make_loader(input_ids, attention_masks, labels, batch_size, shuffle):
    dataset = SmilesTensorDataset(input_ids, attention_masks, labels)

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }

    if NUM_WORKERS > 0:
        loader_kwargs["num_workers"] = NUM_WORKERS
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    return DataLoader(**loader_kwargs)


# ============================================================
# 8. Masked MSE loss for Regression
# ============================================================


def masked_mse_loss(preds, labels):
    valid_mask = labels != -100

    if not valid_mask.any():
        return None

    # Filter out ignored/NaN targets before computing MSE
    valid_preds = preds[valid_mask]
    valid_labels = labels[valid_mask]

    return F.mse_loss(valid_preds, valid_labels)


# ============================================================
# 9. Fast evaluation for Regression
# ============================================================


@torch.no_grad()
def evaluate(model, data_loader, device, num_labels):
    model.eval()

    all_preds = []
    all_labels = []

    total_loss = 0.0
    num_batches = 0

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        autocast_enabled = device.type == "cuda"
        autocast_dtype = torch.bfloat16 if USE_BF16 else torch.float16

        with torch.autocast(
            device_type="cuda",
            dtype=autocast_dtype,
            enabled=autocast_enabled,
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)

            loss = masked_mse_loss(logits, labels)

        if loss is not None:
            total_loss += loss.item()
            num_batches += 1

        # No sigmoid here! Raw logits are our regression predictions
        all_preds.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Flatten arrays and filter valid entries (remove -100 placeholders)
    valid = all_labels != -100
    y_true = all_labels[valid]
    y_pred = all_preds[valid]

    if len(y_true) == 0:
        return 0.0, float("inf"), float("inf"), 0.0

    # Calculate Regression Metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    # Calculate R2 only if variance > 0 (prevents warnings/errors on small weird batches)
    r2 = r2_score(y_true, y_pred) if np.var(y_true) > 1e-6 else 0.0

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

    return avg_loss, rmse, mae, r2


# ============================================================
# 10. Freeze/unfreeze encoder
# ============================================================


def set_encoder_trainable(model, trainable=True):
    for param in model.encoder.parameters():
        param.requires_grad = trainable


# ============================================================
# 11. Optimizer
# ============================================================


def create_optimizer(model, hp):
    trainable_parameters = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = AdamW(trainable_parameters, lr=hp["learning_rate"], weight_decay=hp["weight_decay"])

    return optimizer


# ============================================================
# 12. Save/restore best model (Minimization target)
# ============================================================


class BestCheckpoint:
    def __init__(self):
        # We want to minimize RMSE, so start at infinity
        self.best_score = np.inf
        self.path = None

        if USE_DISK_CHECKPOINT:
            tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
            self.path = tmp.name
            tmp.close()
        else:
            self.state = None

    def update(self, model, score):
        # Improved if score (RMSE) is strictly less than best_score
        if score >= self.best_score:
            return False

        self.best_score = score

        if USE_DISK_CHECKPOINT:
            torch.save(model.state_dict(), self.path)
        else:
            self.state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        return True

    def restore(self, model, device):
        if USE_DISK_CHECKPOINT:
            state = torch.load(self.path, map_location=device, weights_only=True)
            model.load_state_dict(state)
        else:
            state = {k: v.to(device) for k, v in self.state.items()}
            model.load_state_dict(state)

    def cleanup(self):
        if self.path is not None:
            try:
                os.remove(self.path)
            except OSError:
                pass


# ============================================================
# 13. Train one run
# ============================================================


def train_one_run(
    model,
    train_loader,
    val_loader,
    hp,
    device,
    max_epochs,
    patience,
    freeze_encoder=False,
    trial=None,
):

    set_encoder_trainable(model, trainable=not freeze_encoder)
    model.train()

    optimizer = create_optimizer(model, hp)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if USE_BF16 else torch.float16
    scaler = torch.amp.GradScaler(device="cuda", enabled=(use_amp and not USE_BF16))

    checkpoint = BestCheckpoint()
    patience_counter = 0

    best_val_rmse = np.inf

    for epoch in range(max_epochs):
        model.train()

        running_loss = 0.0
        batches_with_loss = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = masked_mse_loss(logits, labels)

            if loss is None:
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            batches_with_loss += 1

        train_loss = running_loss / batches_with_loss if batches_with_loss > 0 else 0.0

        # Evaluate validation metrics
        val_loss, val_rmse, val_mae, val_r2 = evaluate(model, val_loader, device, NUM_LABELS)

        print(
            f"    Epoch {epoch + 1:02d}/{max_epochs} "
            f"| Train loss (MSE): {train_loss:.4f} "
            f"| Val RMSE: {val_rmse:.4f} "
            f"| Val R²: {val_r2:.4f}"
        )

        # Optuna pruning
        if trial is not None:
            trial.report(val_rmse, step=epoch)
            if trial.should_prune():
                checkpoint.cleanup()
                raise optuna.TrialPruned()

        improved = checkpoint.update(model, val_rmse)

        if improved:
            best_val_rmse = val_rmse
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch + 1}")
                break

    checkpoint.restore(model, device)
    checkpoint.cleanup()

    return best_val_rmse


# ============================================================
# 14. Utility for resetting the model
# ============================================================


def restore_initial_weights(model, initial_state, device):
    model.load_state_dict(initial_state)
    model.to(device)


# ============================================================
# 15. Main
# ============================================================

if __name__ == "__main__":
    try:
        smiles_language
    except NameError:
        raise RuntimeError(
            "\n`smiles_language` is not defined.\n\n"
            "Please initialize your FACT SMILES tokenizer/language "
            "object before running this script.\n"
        )

    print("\nCreating global SMILES token cache...")
    token_cache = SMILESTokenCache(smiles_language=smiles_language, max_length=MAX_LENGTH)

    print("\nLoading FACT model once...")
    model = FactForRegression(repo_id=REPO_ID, subfolder=SUBFOLDER, num_labels=NUM_LABELS)
    model = model.to(DEVICE)

    print("Saving initial FACT weights...")
    initial_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print("\nLoading HPO dataset...")
    # UPDATE PATH: Assuming standard scaffold splits for ESOL
    hpo_path = "data/MoleculeNet_Lipophilicity/OOD/repeat_1/fold_0_train.csv"

    hpo_df = pd.read_csv(hpo_path)
    hpo_train_df, hpo_val_df = train_test_split(hpo_df, test_size=0.15, random_state=42)

    print("Tokenizing HPO datasets...")
    hpo_train_ids, hpo_train_masks, hpo_train_labels = dataframe_to_tensors(hpo_train_df, token_cache, label_cols)
    hpo_val_ids, hpo_val_masks, hpo_val_labels = dataframe_to_tensors(hpo_val_df, token_cache, label_cols)

    print("\n========================================")
    print("Running Hyperparameter Optimization")
    print("========================================")

    def objective(trial):
        hp = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-4, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32, 64]),
            "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
        }

        restore_initial_weights(model, {k: v.to(DEVICE) for k, v in initial_state.items()}, DEVICE)

        train_loader = make_loader(
            hpo_train_ids, hpo_train_masks, hpo_train_labels, batch_size=hp["batch_size"], shuffle=True
        )

        val_loader = make_loader(hpo_val_ids, hpo_val_masks, hpo_val_labels, batch_size=hp["batch_size"], shuffle=False)

        val_rmse = train_one_run(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            hp=hp,
            device=DEVICE,
            max_epochs=HPO_EPOCHS,
            patience=PATIENCE,
            freeze_encoder=FREEZE_ENCODER_DURING_HPO,
            trial=trial,
        )

        del train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return val_rmse

    # NOTE: Set direction to minimize for RMSE regression tasks
    study = optuna.create_study(
        direction="minimize", pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )

    study.optimize(objective, n_trials=NUM_HPO_TRIALS, gc_after_trial=True)

    best_hp = study.best_params.copy()
    best_hp["epochs"] = FINAL_EPOCHS

    print("\n========================================")
    print("Best Hyperparameters")
    print("========================================")
    print(best_hp)

    all_test_rmses = []
    all_test_maes = []
    all_test_r2s = []

    print("\n========================================")
    print("Starting Final 3 x 5 Evaluation")
    print("========================================")

    for repeat in range(1, NUM_REPEATS + 1):
        for fold in range(K_FOLDS):
            print("\n----------------------------------------")
            print(f"Repeat {repeat}/{NUM_REPEATS} | Fold {fold + 1}/{K_FOLDS}")
            print("----------------------------------------")

            # UPDATE PATHS for ESOL
            train_path = f"data/MoleculeNet_Lipophilicity/OOD/repeat_{repeat}/fold_{fold}_train.csv"
            test_path = f"data/MoleculeNet_Lipophilicity/OOD/repeat_{repeat}/fold_{fold}_test.csv"

            df_train_full = pd.read_csv(train_path)
            df_test = pd.read_csv(test_path)

            df_train, df_val = train_test_split(df_train_full, test_size=0.15, random_state=42 + fold)

            train_ids, train_masks, train_labels = dataframe_to_tensors(df_train, token_cache, label_cols)
            val_ids, val_masks, val_labels = dataframe_to_tensors(df_val, token_cache, label_cols)
            test_ids, test_masks, test_labels = dataframe_to_tensors(df_test, token_cache, label_cols)

            restore_initial_weights(model, {k: v.to(DEVICE) for k, v in initial_state.items()}, DEVICE)

            train_loader = make_loader(
                train_ids, train_masks, train_labels, batch_size=best_hp["batch_size"], shuffle=True
            )
            val_loader = make_loader(val_ids, val_masks, val_labels, batch_size=best_hp["batch_size"], shuffle=False)
            test_loader = make_loader(
                test_ids, test_masks, test_labels, batch_size=best_hp["batch_size"], shuffle=False
            )

            best_val_rmse = train_one_run(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                hp=best_hp,
                device=DEVICE,
                max_epochs=FINAL_EPOCHS,
                patience=PATIENCE,
                freeze_encoder=FREEZE_ENCODER_DURING_FINAL,
            )

            test_loss, test_rmse, test_mae, test_r2 = evaluate(
                model=model, data_loader=test_loader, device=DEVICE, num_labels=NUM_LABELS
            )

            all_test_rmses.append(test_rmse)
            all_test_maes.append(test_mae)
            all_test_r2s.append(test_r2)

            print(f"\nTest RMSE: {test_rmse:.4f}")
            print(f"Test MAE:  {test_mae:.4f}")
            print(f"Test R²:   {test_r2:.4f}")
            print(f"Best Val RMSE: {best_val_rmse:.4f}")

            del train_loader, val_loader, test_loader
            del train_ids, train_masks, train_labels
            del val_ids, val_masks, val_labels
            del test_ids, test_masks, test_labels

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    all_test_rmses = np.asarray(all_test_rmses, dtype=np.float64)
    all_test_maes = np.asarray(all_test_maes, dtype=np.float64)
    all_test_r2s = np.asarray(all_test_r2s, dtype=np.float64)

    print("\n========================================")
    print("Final 3 x 5 Cross-Validation Result")
    print("========================================")

    print(f"Mean RMSE: {np.mean(all_test_rmses):.4f} ± {np.std(all_test_rmses):.4f}")
    print(f"Mean MAE:  {np.mean(all_test_maes):.4f} ± {np.std(all_test_maes):.4f}")
    print(f"Mean R²:   {np.mean(all_test_r2s):.4f} ± {np.std(all_test_r2s):.4f}")
    print(f"\nNumber of evaluations: {len(all_test_rmses)}")

    results_df = pd.DataFrame(
        {
            "repeat_fold": np.arange(1, len(all_test_rmses) + 1),
            "rmse": all_test_rmses,
            "mae": all_test_maes,
            "r2": all_test_r2s,
        }
    )

    results_df.to_csv("esol_fact_3x5_results.csv", index=False)
    print("\nSaved results to `esol_fact_3x5_results.csv`")
