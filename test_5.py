#!/usr/bin/env python

# In[1]:


# In[6]:


import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error

from experiments import create_dataloader, load_model, load_tokenizer, load_trainer
from experiments.offline_optimization.helpers import load_docking_datasets
from joint_improvement.utils.chemistry import DOCKING_THRESHOLDS
from joint_improvement.utils.reproducibility import set_seed

# In[ ]:


# target = "5ht1b"
seed_ = 42
device = "cuda"
num_workers = 8
print("Using device:", torch.cuda.get_device_name(0))
rng = np.random.RandomState(seed_)
set_seed(seed_, True)

rows = []
for model_ in ["finetune", "finetune_predictive_only"]:
    for target in ["5ht1b", "braf", "fa7", "jak2", "parp1"]:
        docking_threshold = DOCKING_THRESHOLDS[target]
        for seed in range(10):
            for tanimoto in ["low", "high"]:
                print(f"Running test: {model_}, {target}, {seed}, {tanimoto}")
                train_dataset_config = f"configs/datasets/zinc250k/docking/{target}/seed_{seed}/train_dataset_config.json"  # references train_merged.npz in folder {target}
                pretrain_dataset_config = None  # f"configs/datasets/zinc250k/unsupervised/train_dataset_config.json"
                test_dataset_config = f"configs/datasets/zinc250k/docking/{target}/seed_{seed}/test_{tanimoto}_dataset_config.json"  # references test_low/mid/high.npz in folder {target}
                tokenizer_config = "configs/tokenizers/smiles/zinc250k/tokenizer_config.json"
                model_config = "configs/hyformer/docking.json"
                model_ckpt = "results/pretrain/zinc250k/unsupervised/model.pt"

                trainer_config = f"configs/trainers/{model_}.json"
                out_dir = f"results/zinc250k/docking/{target}/{model_}"

                datasets = load_docking_datasets(
                    offline_dataset_config_path=train_dataset_config,
                    pretrain_dataset_config_path=None,
                    test_dataset_config_path=test_dataset_config,
                )

                tokenizer = load_tokenizer(tokenizer_config)

                model = load_model(model_config=model_config, model_ckpt=model_ckpt, device=device)

                trainer = load_trainer(trainer_config=trainer_config, model=model, device=device, out_dir=out_dir)

                train_dataset = datasets["offline"]
                test_dataset = datasets["test"]
                pretrain_dataset = datasets["pretrain"] if "pretrain" in datasets else None

                train_loaders: dict[str, "SequenceDataLoader"] = {}
                val_loaders: dict[str, "SequenceDataLoader"] = {}

                for task_name in trainer.config.tasks.keys():
                    train_loaders[task_name] = create_dataloader(
                        dataset=pretrain_dataset
                        if task_name == "generation" and pretrain_dataset is not None
                        else train_dataset,
                        tokenizer=tokenizer,
                        task_name=task_name,
                        batch_size=trainer.config.batch_size,
                        num_workers=num_workers,
                        device=device,
                        shuffle=True,
                    )
                    val_loaders[task_name] = create_dataloader(
                        dataset=test_dataset,
                        tokenizer=tokenizer,
                        task_name=task_name,
                        batch_size=trainer.config.batch_size,
                        num_workers=num_workers,
                        device=device,
                        shuffle=False,
                    )

                trainer.train(train_loaders=train_loaders, val_loaders=val_loaders)

                with torch.no_grad():
                    outputs = trainer.test(dataloader=val_loaders["prediction"])

                y_true = None
                y_pred = None

                for target_transform in test_dataset.target_transforms:
                    y_true = target_transform.inverse_transform(outputs["true"].detach().cpu().numpy())
                    y_pred = target_transform.inverse_transform(outputs["predicted"].detach().cpu().numpy())

                rmse = float(np.sqrt(mean_squared_error(y_true[:, 0], y_pred[:, 0])))

                rows.append({"model": model_, "target": target, "tanimoto": tanimoto, "seed": seed, "rmse": rmse})

                model.cpu()

                del model
                del trainer
                del train_loaders
                del val_loaders
                del outputs
                del train_dataset
                del test_dataset
                del datasets

                import gc

                gc.collect()
                torch.cuda.empty_cache()

df = pd.DataFrame(rows)

df.to_csv("rmse.csv", index=False)
summary = df.groupby(["model", "target", "tanimoto"])["rmse"].agg(["mean", "std"]).reset_index()

summary["rmse_mean_std"] = summary.apply(lambda x: f"{x['mean']:.4f} ± {x['std']:.4f}", axis=1)

summary.to_csv("rmse_summary.csv", index=False)


# In[ ]:


print(summary)
