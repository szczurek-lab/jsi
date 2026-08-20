import getpass
import os
import random
import shutil
import subprocess
from functools import partial

import args
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from datasets import load_dataset
from fast_transformers.feature_maps import GeneralizedRandomFeatures
from pubchem_encoder import Encoder
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.utilities import rank_zero_only, rank_zero_warn, seed
from rotate_attention.rotate_builder import RotateEncoderBuilder as rotate_builder
from torch import nn

# from apex import optimizers
from torch.utils.data import DataLoader


class LightningModule(pl.LightningModule):
    def __init__(self, config, vocab):
        super().__init__()

        self.save_hyperparameters(config)
        self.vocabulary = vocab
        self.debug = config.debug
        self.text_encoder = Encoder(config.max_len)

        # Word embeddings layer
        n_vocab, d_emb = len(vocab.keys()), config.n_embd

        builder = rotate_builder.from_kwargs(
            n_layers=config.n_layer,
            n_heads=config.n_head,
            query_dimensions=config.n_embd // config.n_head,
            value_dimensions=config.n_embd // config.n_head,
            feed_forward_dimensions=config.n_embd,
            attention_type="linear",
            feature_map=partial(GeneralizedRandomFeatures, n_dims=config.num_feats),
            activation="gelu",
        )
        self.pos_emb = None
        self.tok_emb = nn.Embedding(n_vocab, config.n_embd)
        self.drop = nn.Dropout(config.d_dropout)
        self.blocks = builder.get()
        self.lang_model = self.lm_layer(config.n_embd, n_vocab)
        self.train_config = config

        if config.restart_path == "":
            seed.seed_everything(config.seed)

    class lm_layer(nn.Module):
        def __init__(self, n_embd, n_vocab):
            super().__init__()
            self.embed = nn.Linear(n_embd, n_embd)
            self.ln_f = nn.LayerNorm(n_embd)
            self.head = nn.Linear(n_embd, n_vocab, bias=False)

        def forward(self, tensor):
            tensor = self.embed(tensor)
            tensor = F.gelu(tensor)
            tensor = self.ln_f(tensor)
            tensor = self.head(tensor)
            return tensor

    def on_save_checkpoint(self, checkpoint):
        out_dict = dict()
        out_dict["torch_state"] = torch.get_rng_state()
        out_dict["cuda_state"] = torch.cuda.get_rng_state()
        if np:
            out_dict["numpy_state"] = np.random.get_state()
        if random:
            out_dict["python_state"] = random.getstate()
        checkpoint["rng"] = out_dict

    def on_load_checkpoint(self, checkpoint):
        rng = checkpoint["rng"]
        for key, value in rng.items():
            if key == "torch_state":
                torch.set_rng_state(value)
            elif key == "cuda_state":
                torch.cuda.set_rng_state(value)
            elif key == "numpy_state":
                np.random.set_state(value)
            elif key == "python_state":
                random.setstate(value)
            else:
                print("unrecognized state")

    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear,)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = "%s.%s" % (mn, pn) if mn else pn

                if pn.endswith("bias"):
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)

        if self.pos_emb != None:
            no_decay.add("pos_emb")

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert len(param_dict.keys() - union_params) == 0, (
            "parameters %s were not separated into either decay/no_decay set!"
            % (str(param_dict.keys() - union_params),)
        )

        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": 0.0},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        betas = (0.9, 0.99)
        learning_rate = self.train_config.lr_start * self.train_config.lr_multiplier
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        return optimizer

    # def training_step(self, batch, batch_idx):
    #   idxl = batch[0]
    #    targetsl = batch[1]

    #    loss = 0
    #    loss_tmp = 0
    #    for chunk in range(len(idxl)):
    #        idx = idxl[chunk]
    #        targets = targetsl[chunk]
    #        b, t = idx.size()
    #        token_embeddings = self.tok_emb(idx)
    #        x = self.drop(token_embeddings)
    #        x = self.blocks(x)
    #        logits = self.lang_model(x)

    #        if targets is not None:
    #            logits = logits.view(-1, logits.size(-1))
    #            targets = targets.view(-1)
    #            true_token_lprobs = F.cross_entropy(logits, targets, ignore_index=-100)
    #            loss_tmp = true_token_lprobs / len(idxl)
    #        if chunk < len(idxl)-1:
    #            loss_tmp.backward()
    #            loss += loss_tmp.detach()
    #        else:
    #            loss += loss_tmp
    #    self.log('train_loss', loss, on_step=True)
    #    return {'loss': loss}
    def training_step(self, batch, batch_idx):
        idxl = batch[0]
        targetsl = batch[1]

        total_loss = 0
        for chunk in range(len(idxl)):
            idx = idxl[chunk]
            targets = targetsl[chunk]
            b, t = idx.size()
            token_embeddings = self.tok_emb(idx)
            x = self.drop(token_embeddings)
            x = self.blocks(x)
            logits = self.lang_model(x)

            if targets is not None:
                logits = logits.view(-1, logits.size(-1))
                targets = targets.view(-1)
                true_token_lprobs = F.cross_entropy(logits, targets, ignore_index=-100)
                loss_tmp = true_token_lprobs / len(idxl)
                total_loss += loss_tmp

        self.log("train_loss", total_loss, on_step=True)
        return {"loss": total_loss}

    def validation_epoch_end(self, outputs):
        if not outputs:
            return
        avg_loss = torch.tensor([output["loss"] for output in outputs]).mean()
        loss = {"loss": avg_loss.item()}
        self.log("validation_loss", loss["loss"])

    def validation_step(self, batch, batch_idx):
        idxl = batch[0]
        targetsl = batch[1]

        total_loss = 0
        for chunk in range(len(idxl)):
            idx = idxl[chunk]
            targets = targetsl[chunk]
            b, t = idx.size()
            token_embeddings = self.tok_emb(idx)
            x = self.drop(token_embeddings)
            x = self.blocks(x)
            logits = self.lang_model(x)

            if targets is not None:
                logits = logits.view(-1, logits.size(-1))
                targets = targets.view(-1)
                true_token_lprobs = F.cross_entropy(logits, targets, ignore_index=-100)
                loss_tmp = true_token_lprobs / len(idxl)
                total_loss += loss_tmp

        self.log("val_loss", total_loss, on_step=True)
        return {"loss": total_loss}

    # def validation_step(self, batch, batch_idx):
    #    idxl = batch[0]
    #    targetsl = batch[1]

    #    loss = 0
    #    loss_tmp = 0
    #    for chunk in range(len(idxl)):
    #        idx = idxl[chunk]
    #        targets = targetsl[chunk]
    #        b, t = idx.size()
    #        token_embeddings = self.tok_emb(idx)
    #        x = self.drop(token_embeddings)
    #        x = self.blocks(x)
    #        logits = self.lang_model(x)

    #        if targets is not None:
    #            logits = logits.view(-1, logits.size(-1))
    #            targets = targets.view(-1)
    #            true_token_lprobs = F.cross_entropy(logits, targets, ignore_index=-100)
    #            loss_tmp = true_token_lprobs / len(idxl)
    #        if chunk < len(idxl)-1:
    #            loss += loss_tmp.detach()
    #        else:
    #            loss += loss_tmp
    #    self.log('val_loss', loss, on_step=True)
    #    return {'loss': loss}


class MoleculeModule(pl.LightningDataModule):
    def __init__(self, max_len, data_paths, train_args):
        super().__init__()
        self.data_paths = data_paths  # Dict like {'train': 'train.smi', 'test': 'test.smi'}
        self.train_args = train_args
        print(train_args)
        self.text_encoder = Encoder(max_len)
        self.train_dataset = None
        self.val_dataset = None
        self.cache_files = []

    def prepare_data(self):
        pass

    def get_vocab(self):
        return self.text_encoder.char2id

    def get_cache(self):
        return self.cache_files

    def setup(self, stage=None):
        cache_dir = os.path.join("/tmp", getpass.getuser(), "molformer_cache")

        # Load custom train and test .smi files using Hugging Face text dataset loader
        dataset_dict = load_dataset("text", data_files=self.data_paths, cache_dir=cache_dir)

        self.train_dataset = dataset_dict["train"]
        if "test" in dataset_dict:
            self.val_dataset = dataset_dict["test"]
        elif "validation" in dataset_dict:
            self.val_dataset = dataset_dict["validation"]
        else:
            self.val_dataset = None

        if hasattr(dataset_dict, "cache_files") and dataset_dict.cache_files:
            for cache in dataset_dict.cache_files:
                # Handle both dict objects and plain string paths
                if isinstance(cache, dict):
                    filename = cache.get("filename", "")
                else:
                    filename = str(cache)

                if filename:
                    tmp = "/".join(filename.split("/")[:4])
                    self.cache_files.append(tmp)

    def train_dataloader(self):
        # Copy train_args and force drop_last=True to prevent uneven final batches across 8 GPUs
        train_config = self.train_args.copy()
        train_config["drop_last"] = True

        return DataLoader(self.train_dataset, collate_fn=self.text_encoder.process, **train_config)

    def val_dataloader(self):
        if self.val_dataset is not None:
            val_config = {
                "batch_size": self.train_args["batch_size"],
                "num_workers": self.train_args["num_workers"],
                "pin_memory": False,
                # Explicitly match worker and batch configurations safely
            }
            return DataLoader(self.val_dataset, collate_fn=self.text_encoder.process, **val_config)
        return None

    # def val_dataloader(self):
    #     if self.val_dataset is not None:
    #         return DataLoader(
    #             self.val_dataset,
    #             collate_fn=self.text_encoder.process,
    #             **self.train_args
    #         )
    #     return None

    def test_dataloader(self):
        return self.val_dataloader()


class CheckpointEveryNSteps(pl.Callback):
    def __init__(self, save_step_frequency=-1, prefix="N-Step-Checkpoint", use_modelcheckpoint_filename=False):
        self.save_step_frequency = save_step_frequency
        self.prefix = prefix
        self.use_modelcheckpoint_filename = use_modelcheckpoint_filename

    def on_batch_end(self, trainer: pl.Trainer, _):
        epoch = trainer.current_epoch
        global_step = trainer.global_step

        if global_step % self.save_step_frequency == 0 and self.save_step_frequency > 10:
            if self.use_modelcheckpoint_filename:
                filename = trainer.checkpoint_callback.filename
            else:
                filename = f"{self.prefix}_{epoch}_{global_step}.ckpt"
            ckpt_path = os.path.join(trainer.checkpoint_callback.dirpath, filename)
            trainer.save_checkpoint(ckpt_path)


class ModelCheckpointAtEpochEnd(pl.Callback):
    def on_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        metrics["epoch"] = trainer.current_epoch
        if trainer.disable_validation:
            trainer.checkpoint_callback.on_validation_end(trainer, pl_module)


@rank_zero_only
def remove_tree(cachefiles):
    if type(cachefiles) == type([]):
        cachefiles = list(set(cachefiles))
        for cache in cachefiles:
            if os.path.exists(cache):
                shutil.rmtree(cache)
    else:
        if cachefiles and os.path.exists(cachefiles):
            shutil.rmtree(cachefiles)


def get_nccl_socket_ifname():
    ipa = subprocess.run(["ip", "a"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = ipa.stdout.decode("utf-8").split("\n")
    all_names = []
    name = None
    for line in lines:
        if line and not line[0] == " ":
            name = line.split(":")[1].strip()
            continue
        if "link/infiniband" in line:
            all_names.append(name)
    if all_names:
        os.environ["NCCL_SOCKET_IFNAME"] = ",".join(all_names)


def fix_infiniband():
    get_nccl_socket_ifname()
    os.environ["NCCL_IB_CUDA_SUPPORT"] = "1"
    ibv = subprocess.run("ibv_devinfo", stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = ibv.stdout.decode("utf-8").split("\n")
    exclude = ""
    for line in lines:
        if "hca_id:" in line:
            name = line.split(":")[1].strip()
        if "\tport:" in line:
            port = line.split(":")[1].strip()
        if "link_layer:" in line and "Ethernet" in line:
            exclude = exclude + f"{name}:{port},"
    if exclude:
        exclude = "^" + exclude[:-1]
        os.environ["NCCL_IB_HCA"] = exclude


def main():
    fix_infiniband()

    config = args.parse_args()

    # Slurm & Cluster Multi-Node Setup
    # if config.num_nodes > 1:
    #     if "SLURM_JOB_NODELIST" in os.environ:
    #         node_list_cmd = subprocess.run(['scontrol', 'show', 'hostnames', os.environ["SLURM_JOB_NODELIST"]], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    #         host_list = node_list_cmd.stdout.decode('utf-8').splitlines()
    #         os.environ["MASTER_ADDR"] = host_list[0]
    #         os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "54966")
    #         os.environ["NODE_RANK"] = str(os.environ.get("SLURM_NODEID", host_list.index(os.environ["SLURM_NODENAME"])))
    if config.num_nodes > 1:
        if "SLURM_JOB_NODELIST" in os.environ:
            node_list_cmd = subprocess.run(
                ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            host_list = node_list_cmd.stdout.decode("utf-8").splitlines()
            os.environ["MASTER_ADDR"] = host_list[0]
            os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "54966")

            # Safely determine node rank without triggering a KeyError
            if "SLURM_NODEID" in os.environ:
                os.environ["NODE_RANK"] = os.environ["SLURM_NODEID"]
            else:
                current_node = (
                    os.environ.get("SLURM_NODENAME") or os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME")
                )
                if current_node in host_list:
                    os.environ["NODE_RANK"] = str(host_list.index(current_node))
                else:
                    raise KeyError(
                        "Could not determine node rank: neither SLURM_NODEID nor a matching hostname was found in the environment variables."
                    )
        elif "LSB_MCPU_HOSTS" in os.environ:
            LSB_MCPU_HOSTS = os.environ["LSB_MCPU_HOSTS"].split(" ")
            HOST_LIST = LSB_MCPU_HOSTS[::2]
            os.environ["MASTER_ADDR"] = HOST_LIST[0]
            os.environ["MASTER_PORT"] = "54966"
            os.environ["NODE_RANK"] = str(HOST_LIST.index(os.environ["HOSTNAME"]))

        os.environ["NCCL_DEBUG"] = "INFO"
        print(
            "Using "
            + str(config.num_nodes)
            + " Nodes---------------------------------------------------------------------"
        )
        print(
            "Using "
            + str(torch.cuda.device_count())
            + " GPUs---------------------------------------------------------------------"
        )
    else:
        print(
            "Using "
            + str(config.num_nodes)
            + " Node----------------------------------------------------------------------"
        )
        print(
            "Using "
            + str(torch.cuda.device_count())
            + " GPUs---------------------------------------------------------------------"
        )

    # Slurm & Cluster Multi-Node Setup
    # if config.num_nodes > 1:
    #     if "SLURM_JOB_NODELIST" in os.environ:
    #         node_list_cmd = subprocess.run(['scontrol', 'show', 'hostnames', os.environ["SLURM_JOB_NODELIST"]], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    #         host_list = node_list_cmd.stdout.decode('utf-8').splitlines()
    #         os.environ["MASTER_ADDR"] = host_list[0]
    #         os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "54966")

    #         # Safely determine node rank without triggering a KeyError
    #         if "SLURM_NODEID" in os.environ:
    #             os.environ["NODE_RANK"] = os.environ["SLURM_NODEID"]
    #         else:
    #             current_node = os.environ.get("SLURM_NODENAME") or os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME")
    #             if current_node in host_list:
    #                 os.environ["NODE_RANK"] = str(host_list.index(current_node))
    #             else:
    #                 raise KeyError("Could not determine node rank: neither SLURM_NODEID nor a matching hostname was found in the environment variables.")

    # train_config = {'batch_size': config.n_batch, 'num_workers': config.n_workers, 'pin_memory': True}
    # train_config = {
    #     'batch_size': config.n_batch,
    #     'num_workers': config.n_workers,
    #     'pin_memory': True,
    #     'persistent_workers': True
    #     if config.n_workers > 0
    #     else False,  # Keeps worker processes alive across epochs
    #     'prefetch_factor': 2
    #     if config.n_workers > 0
    #     else None,  # Prefetches batches to GPU memory
    # }
    train_config = {
        "batch_size": config.n_batch,
        "num_workers": config.n_workers,
        "pin_memory": False,
    }
    if config.n_workers > 0:
        train_config["persistent_workers"] = True
        train_config["prefetch_factor"] = 2

    # Map your custom dataset files (train.smi and test.smi)
    data_paths = {"train": "../../data/chembl/data/smi/train.smi", "test": "../../data/chembl/data/smi/test.smi"}

    # checkpoint_callback = pl.callbacks.ModelCheckpoint(period=1, save_top_k=-1, verbose=True)
    train_loader = MoleculeModule(config.max_len, data_paths, train_config)
    train_loader.setup()
    cachefiles = train_loader.get_cache()
    model = LightningModule(config, train_loader.get_vocab())

    early_stop_callback = EarlyStopping(
        monitor="validation_loss",  # Matches the key logged in validation_epoch_end
        min_delta=0.001,  # Minimum change to qualify as an improvement
        patience=2,  # Stop after 3 validation checks with no improvement
        verbose=True,
        mode="min",  # We want to minimize validation loss
    )

    trainer = pl.Trainer(
        default_root_dir=config.root_dir,
        max_epochs=config.max_epochs,
        accelerator=config.accelerator,
        num_nodes=config.num_nodes,
        gpus=config.gpus,
        callbacks=[
            ModelCheckpointAtEpochEnd(),
            CheckpointEveryNSteps(config.checkpoint_every),  # This handles your 1000-step saves
            early_stop_callback,  # This handles early stopping based on your 200-step validation
        ],
        # REMOVE: checkpoint_callback=checkpoint_callback,
        resume_from_checkpoint=config.restart_path if config.restart_path != "" else None,
        accumulate_grad_batches=config.grad_acc,
        num_sanity_val_steps=10,
        val_check_interval=config.eval_every,  # This handles validation every 200 steps
        weights_summary="full",
    )

    try:
        trainer.fit(model, train_loader)
    except Exception as exp:
        print(type(exp))
        print(exp)
        rank_zero_warn("We have caught an error, trying to shut down gracefully")
        remove_tree(cachefiles)

    if config.debug is True:
        pass
    else:
        rank_zero_warn("Debug mode not found erasing cache")
        remove_tree(cachefiles)


if __name__ == "__main__":
    main()
