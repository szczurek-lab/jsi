import json
import math
import os

import torch
import torch.distributed as dist
from datasets import load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaForMaskedLM,
    Trainer,
    TrainingArguments,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class CustomTrainer(Trainer):
    """
    Subclassed Trainer to safely remove 'num_items_in_batch' injected by newer
    HuggingFace transformers versions before passing inputs into model.forward().
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("num_items_in_batch", None)
        return super().compute_loss(model, inputs, return_outputs=return_outputs)


def compute_metrics(eval_preds):
    predictions, labels = eval_preds

    masked_positions = labels != -100
    masked_preds = predictions[masked_positions]
    masked_labels = labels[masked_positions]

    if len(masked_labels) == 0:
        return {"accuracy": 0.0}

    accuracy = (masked_preds == masked_labels).mean()

    return {"accuracy": float(accuracy)}


def preprocess_logits_for_metrics(logits, labels):
    """
    Applies argmax to the logits on the fly during evaluation.
    Prevents Out-Of-Memory errors by shrinking accumulated predictions
    from [Batch, SeqLen, Vocab] to [Batch, SeqLen].
    """
    if isinstance(logits, tuple):
        logits = logits[0]

    return logits.argmax(dim=-1)


def main():
    # Define masking ratios to experiment with
    MASKING_RATIOS = [0.5, 0.6, 0.7, 0.8, 0.9]

    # 1. Load Tokenizer
    tokenizer = PreTrainedTokenizerFast.from_pretrained("../tokenizer/chembl_smiles_tokenizer")

    # 2. Load and Tokenize Dataset ONCE (Safely guarded for Multi-GPU)
    print("Loading raw dataset...")
    raw_dataset = load_dataset(
        "text",
        data_files={
            "train": "./data/chembl/data/smi/train.smi",
            "test": "./data/chembl/data/smi/test.smi",
        },
    )

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=480,
            return_special_tokens_mask=True,
        )

    # Guard tokenization to avoid race conditions across multi-GPU ranks
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        print("Tokenizing dataset on main process...")
        tokenized_dataset = raw_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
            num_proc=8,
        )

    if dist.is_available() and dist.is_initialized():
        dist.barrier()  # Other ranks wait here until Rank 0 finishes tokenizing

    if local_rank != 0:
        tokenized_dataset = raw_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
            num_proc=8,
        )

    # Store final summary metrics across all ratios
    experiment_results = {}

    # 3. Experiment Loop over Masking Ratios
    for ratio in MASKING_RATIOS:
        print("\n" + "=" * 50)
        print(f" STARTING EXPERIMENT WITH MASKING RATIO: {ratio}")
        print("=" * 50 + "\n")

        run_name = f"roberta-base-smiles-mlm-ratio-{ratio}"
        output_dir = f"/p/scratch/hai_1287/pavlov2/checkpoints/roberta-pretrain/ratio_{ratio}"

        # Create DataCollator dynamically with the current ratio
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=ratio,
        )

        # Standard RoBERTa-Base Architecture (~86M parameters)
        config = RobertaConfig(
            vocab_size=len(tokenizer),
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            max_position_embeddings=482,  # max_length (480) + pad_token_id offset (2)
            pad_token_id=tokenizer.pad_token_id,
            mask_token_id=tokenizer.mask_token_id,
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
            attn_implementation="sdpa",  # Native PyTorch FlashAttention-2
        )

        model = RobertaForMaskedLM(config)

        # Training Arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            remove_unused_columns=False,
            # --- Batch Setup ---
            per_device_train_batch_size=128,
            gradient_checkpointing=False,
            ddp_find_unused_parameters=False,
            # --- Hyperparameters ---
            learning_rate=2e-4,
            warmup_steps=1000,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            adam_beta1=0.9,
            adam_beta2=0.999,
            max_grad_norm=1.0,
            num_train_epochs=50,
            # --- Precision ---
            bf16=True,
            fp16=False,
            tf32=True,
            # --- Logging & Evaluation ---
            logging_strategy="steps",
            logging_steps=500,
            eval_strategy="epoch",
            save_strategy="epoch",
            # --- DISK SPACE PROTECTION (Fixes Write Failure Error) ---
            save_total_limit=2,  # Keep ONLY the 2 most recent checkpoints per ratio
            save_only_model=True,  # Skip saving optimizer states (saves ~75% disk space)
            load_best_model_at_end=True,
            metric_for_best_model="loss",
            greater_is_better=False,
            report_to="none",
            run_name=run_name,
            dataloader_num_workers=8,
            dataloader_pin_memory=True,
            dataloader_persistent_workers=True,
        )

        trainer = CustomTrainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"],
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.001)],
        )

        # Train model
        trainer.train()

        # Evaluate model
        eval_results = trainer.evaluate()
        eval_loss = eval_results.get("eval_loss", float("nan"))
        eval_acc = eval_results.get("eval_accuracy", 0.0)
        perplexity = math.exp(eval_loss) if not math.isnan(eval_loss) else None

        # Save metrics for summary
        experiment_results[f"ratio_{ratio}"] = {
            "masking_ratio": ratio,
            "eval_loss": eval_loss,
            "eval_accuracy": eval_acc,
            "eval_perplexity": perplexity,
        }

        # Save model & tokenizer explicitly for this run
        trainer.save_model(os.path.join(output_dir, "best_model"))
        tokenizer.save_pretrained(os.path.join(output_dir, "best_model"))

        print(f"Results for Ratio {ratio}: Acc = {eval_acc * 100:.2f}%, Perplexity = {perplexity:.2f}")

    # 4. Save aggregated summary to Scratch
    summary_path = "/p/scratch/hai_1287/pavlov2/checkpoints/roberta-pretrain/masking_ratio_experiments_summary.json"
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    if local_rank == 0:
        with open(summary_path, "w") as f:
            json.dump(experiment_results, f, indent=4)

        print("\n" + "=" * 50)
        print(f" ALL EXPERIMENTS COMPLETED. Summary saved to {summary_path}")
        print("=" * 50)


if __name__ == "__main__":
    main()
