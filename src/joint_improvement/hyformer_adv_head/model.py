# model.py
from __future__ import annotations

import torch
from torch import nn

from .config import HyformerConfig
from .layers.adv_head import EnvironmentAdversaryHeadModule
from .layers.prediction_head import PredictionHeadModule
from .layers.transformer_layer import TransformerLayer
from .losses import compute_lm_loss, compute_mlm_loss, compute_prediction_loss
from .outputs import ModelOutput
from .pretrained import PretrainedMixin


class Hyformer(PretrainedMixin, nn.Module):
    """
    Hyformer backbone model.

    Parameters
    ----------
    vocab_size : int
        Size of the vocabulary (number of tokens).
    d_model : int
        Model dimension (hidden size).
    n_heads : int
        Number of attention heads.
    n_layers : int
        Number of decoder blocks (transformer layers).
    max_seq_len : int
        Maximum sequence length for positional encodings and attention masks.

    Attributes
    ----------
    vocab_size : int
        Size of the vocabulary.
    num_prediction_tasks : int | None
        Number of prediction tasks (if prediction head is enabled).
    embed : nn.Embedding
        Token embedding layer of shape [vocab_size, d_model].
    blocks : nn.ModuleList
        List of decoder blocks, each containing attention and MLP sub-layers.
    final_norm : nn.LayerNorm
        Final layer normalization applied before the task heads.
    heads : nn.ModuleDict
        Task-specific heads. Contains "lm", "mlm", and optionally "prediction".
        The "lm" and "mlm" heads are weight-tied with the embedding layer.
        The "prediction" head is a PredictionHeadModule following DINOv2 best practices
        (LayerNorm, dropout, classifier) and uses the CLS token representation.

    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_seq_len: int,
        attn_dropout_p: float = 0.0,
        rms_norm_eps: float = 1e-5,
        num_prediction_tasks: int | None = None,
        prediction_task_type: str | None = None,
        predictor_dropout_p: float = 0.0,
        predictor_head_depth: int = 1,
        predictor_head_act_fn: str = "gelu",
        adversarial_heads: dict | None = None,
        # num_env_tasks: int | None = None,
        # env_task_type: str | None = None,
        # env_lambda_: float | None = 0.1, # weight/importance of the adv head in the lost function
        generator_type: str | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_prediction_tasks = num_prediction_tasks
        self.prediction_task_type = prediction_task_type

        # self.num_env_tasks = num_env_tasks
        # self.env_task_type = env_task_type
        # self.env_lambda_ = env_lambda_[0]

        # self.adversarial_heads = adversarial_heads

        self.generator_type = generator_type

        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                TransformerLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    max_seq_len=max_seq_len,
                    attn_dropout_p=attn_dropout_p,
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.RMSNorm(d_model, eps=rms_norm_eps)

        self.heads = nn.ModuleDict(
            {
                "lm": nn.Linear(d_model, vocab_size, bias=False),
                "mlm": nn.Linear(d_model, vocab_size, bias=False),
            }
        )

        # Weight tying: both heads share embedding weights
        self.heads["lm"].weight = self.embed.weight
        self.heads["mlm"].weight = self.embed.weight

        if num_prediction_tasks is not None and prediction_task_type is not None:
            self.heads["prediction"] = PredictionHeadModule(
                d_model=d_model,
                num_targets=num_prediction_tasks,
                predictor_dropout_p=predictor_dropout_p,
                predictor_head_depth=predictor_head_depth,
                predictor_head_act_fn=predictor_head_act_fn,
            )

            self.adv_heads = nn.ModuleDict()
            self.adv_task_types = {}
            self.adv_lambdas = {}

            if adversarial_heads is not None:
                for adv_head in adversarial_heads:
                    name = adv_head["name"]
                    hidden_dim = adv_head.get("hidden_dim", d_model // 4)
                    self.adv_heads[name] = EnvironmentAdversaryHeadModule(
                        d_model=d_model,
                        hidden_dim=hidden_dim,
                        num_targets=adv_head["num_tasks"],
                        dropout_p=adv_head["dropout_p"],
                        head_depth=adv_head["head_depth"],
                        head_act_fn=adv_head["head_act_fn"],
                    )
                    self.adv_task_types[name] = adv_head["task_type"]
                    self.adv_lambdas[name] = adv_head["lambda"]

        # if num_env_tasks is not None and env_task_type is not None and self.env_lambda_ is not None and self.env_lambda_ > 0.0:
        #     self.heads["env"] = EnvironmentAdversaryHeadModule(
        #         d_model=d_model,
        #         num_targets=num_env_tasks,
        #         predictor_dropout_p=predictor_dropout_p,
        #         predictor_head_depth=predictor_head_depth,
        #         predictor_head_act_fn=predictor_head_act_fn,
        #     )

        self._init_weights()

    def forward(
        self,
        input_ids: torch.Tensor,
        task: str,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        adv_targets: dict[str, torch.Tensor] | None = None,
        step: int | None = None,
        max_steps: int | None = None,
    ) -> ModelOutput:
        if task not in self.heads and task != "prediction_plus_adv":
            raise ValueError(f"Unknown task '{task}'. Available heads: {list(self.heads.keys())}")

        B, T = input_ids.shape
        is_causal = task == "lm"

        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(
                x,
                is_causal=is_causal,
                attn_mask=None if is_causal else attention_mask,
            )
        x = self.norm(x)

        pooled = x[:, 0, :]
        adv_logits = {}
        adv_loss = None
        adv_losses = {}

        if task == "prediction_plus_adv":
            # Only mandate step/max_steps if the model is actively training
            if self.training and (step is None or max_steps is None):
                raise ValueError("step and max_steps must be provided during training for prediction_plus_adv")

            # Safe fallbacks for inference so the head doesn't crash
            eval_step = step if step is not None else 0
            eval_max_steps = max_steps if max_steps is not None else 1

            logits = self.heads["prediction"](pooled)

            if len(self.adv_heads) > 0:
                for name, head in self.adv_heads.items():
                    # Pass the safe fallbacks
                    adv_logits[name] = head(pooled, eval_step, eval_max_steps)

                # ----------------------------------------------------
                # 2. COMPUTE ADVERSARIAL LOSS (Only if targets exist)
                # ----------------------------------------------------
                if adv_targets is not None:
                    total_adv_loss = None

                    for name in self.adv_heads.keys():
                        if name in adv_targets:
                            target = adv_targets[name]
                            this_loss = compute_prediction_loss(
                                adv_logits[name],
                                target,
                                ignore_index=-1,
                                reduction="mean",
                                prediction_task_type=self.adv_task_types[name],
                            )

                            # Save the individual RAW loss for plotting
                            adv_losses[name] = this_loss

                            # Scale by lambda for the optimizer
                            weighted_loss = self.adv_lambdas[name] * this_loss

                            if total_adv_loss is None:
                                total_adv_loss = weighted_loss
                            else:
                                total_adv_loss = total_adv_loss + weighted_loss

                    adv_loss = total_adv_loss

        elif task == "prediction":
            logits = self.heads["prediction"](pooled)

        else:  # lm or mlm
            logits = self.heads[task](x)

        # logger.info(f"adv_logits: {adv_logits}")

        loss = None
        pred_loss = None

        if task == "prediction":
            if targets is not None:
                if self.num_prediction_tasks is None:
                    raise ValueError("num_prediction_tasks must be set for prediction task")
                if self.prediction_task_type is None:
                    raise ValueError("prediction_task_type must be set for prediction task")

                pred_loss = compute_prediction_loss(
                    logits,
                    targets,
                    ignore_index=-1,
                    reduction="mean",
                    prediction_task_type=self.prediction_task_type,
                )
                loss = pred_loss

        elif task == "prediction_plus_adv":
            if targets is not None:
                if self.num_prediction_tasks is None:
                    raise ValueError("num_prediction_tasks must be set for prediction task")
                if self.prediction_task_type is None:
                    raise ValueError("prediction_task_type must be set for prediction task")

                pred_loss = compute_prediction_loss(
                    logits,
                    targets,
                    ignore_index=-1,
                    reduction="mean",
                    prediction_task_type=self.prediction_task_type,
                )

                if adv_loss is not None:
                    loss = pred_loss + adv_loss
                else:
                    loss = pred_loss

        elif labels is not None:
            if task == "lm":
                loss = compute_lm_loss(logits, labels, shift_labels=is_causal)
            elif task == "mlm":
                loss = compute_mlm_loss(logits, labels)

        extras = {"hidden_states": x, "adv_losses": adv_losses}

        # divide the adversarial loss in multiple adv losses that can be plotted
        return ModelOutput(
            logits=logits,
            adv_logits=adv_logits,
            pred_loss=pred_loss,
            adv_loss=adv_loss,
            loss=loss,
            extras=extras,
        )

    @torch.inference_mode()
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run the prediction head and return post-processed predictions.

        Returns
        -------
        torch.Tensor
            - regression: raw logits of shape [B, num_prediction_tasks]
            - binary_classification / multilabel_classification: sigmoid(logits)
        """
        if "prediction" not in self.heads:
            raise ValueError("Prediction head is not enabled (missing heads['prediction']).")
        if self.prediction_task_type is None:
            raise ValueError("prediction_task_type must be set to use predict().")

        logits = self.forward(input_ids=input_ids, attention_mask=attention_mask, task="prediction").logits

        if self.prediction_task_type == "regression":
            return logits
        if self.prediction_task_type in (
            "binary_classification",
            "multilabel_classification",
        ):
            return torch.sigmoid(logits)
        raise ValueError(
            "prediction_task_type must be one of 'regression', 'binary_classification', 'multilabel_classification'."
        )

    # def _init_weights(self) -> None:

    #     nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    #     tied_heads = {self.heads["lm"], self.heads["mlm"]}
    #     prediction_head_classifier = None
    #     if hasattr(self, "heads") and "prediction" in self.heads:
    #         prediction_head_classifier = self.heads["prediction"].classifier

    #     for module in self.modules():
    #         if isinstance(module, nn.Linear):
    #             # Skip weight-tied heads (already initialized via embed.weight)
    #             if module in tied_heads:
    #                 continue
    #             # Skip prediction head classifier (initialized by PredictionHeadModule itself)
    #             if module is prediction_head_classifier:
    #                 continue
    #             nn.init.normal_(module.weight, mean=0.0, std=0.02)
    #             if module.bias is not None:
    #                 nn.init.zeros_(module.bias)

    def _init_weights(self) -> None:

        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        tied_heads = {self.heads["lm"], self.heads["mlm"]}

        # Linear layers that should keep their own initialization
        skip_modules = set()

        if hasattr(self, "heads"):
            for head in self.heads.values():
                if hasattr(head, "classifier"):
                    skip_modules.add(head.classifier)

        if hasattr(self, "adv_heads"):
            for head in self.adv_heads.values():
                if hasattr(head, "classifier"):
                    skip_modules.add(head.classifier)

        for module in self.modules():
            if not isinstance(module, nn.Linear):
                continue

            # weight tying
            if module in tied_heads:
                continue

            # head-specific initialization
            if module in skip_modules:
                continue

            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_num_params(self, trainable_only: bool = False) -> int:
        """Get the number of parameters in the model.

        Parameters
        ----------
        trainable_only : bool, default=False
            If True, only count trainable parameters. If False, count all parameters.

        Returns
        -------
        int
            Number of parameters in the model.

        Examples
        --------
        >>> model = Hyformer.from_config(config)
        >>> total_params = model.get_num_params()
        >>> trainable_params = model.get_num_params(trainable_only=True)
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_config(cls, config: HyformerConfig) -> Hyformer:
        """Create Hyformer model from configuration.

        Parameters
        ----------
        config : HyformerConfig
            Model configuration.

        Returns
        -------
        Hyformer
            Instantiated Hyformer model.

        Examples
        --------
        >>> config = HyformerConfig.from_pretrained("configs/hyformer/base.json")
        >>> model = Hyformer.from_config(config)
        """
        config_dict = config.to_dict()
        generator_type = config_dict["generator_type"]
        init_kwargs = {
            "vocab_size": int(config_dict["vocab_size"]),
            "d_model": int(config_dict["d_model"]),
            "n_heads": int(config_dict["n_heads"]),
            "n_layers": int(config_dict["n_layers"]),
            "max_seq_len": int(config_dict["max_seq_len"]),
            "attn_dropout_p": float(config_dict["attn_dropout_p"]),
            "rms_norm_eps": float(config_dict["rms_norm_eps"]),
            "num_prediction_tasks": (
                int(config_dict["num_prediction_tasks"])
                if config_dict.get("num_prediction_tasks") is not None
                else None
            ),
            "prediction_task_type": config_dict.get("prediction_task_type"),
            "predictor_dropout_p": float(config_dict["predictor_dropout_p"]),
            "predictor_head_depth": int(config_dict["predictor_head_depth"]),
            "predictor_head_act_fn": config_dict["predictor_head_act_fn"],
            "adversarial_heads": config_dict.get("adversarial_heads"),
            # "num_env_tasks": (
            #     int(config_dict["num_env_tasks"])
            #     if config_dict.get("num_env_tasks") is not None
            #     else None
            # ),
            # "env_task_type": config_dict.get("env_task_type", None),
            # "env_lambda_": (
            #     float(config_dict["env_lambda_"] )
            #     if config_dict.get("env_lambda_") is not None
            #     else None,
            # )
            # add the new parameters here
        }
        if generator_type == "unconditional":
            from joint_improvement.generators import UnconditionalGeneratorMixin

            HyformerClass = type("Hyformer", (UnconditionalGeneratorMixin, cls), {})
            return HyformerClass(**init_kwargs)
        elif generator_type == "tasar":
            from joint_improvement.generators import TasarMixin

            HyformerClass = type("Hyformer", (TasarMixin, cls), {})
            return HyformerClass(**init_kwargs)
        elif generator_type == "tasar_legacy":
            from joint_improvement.generators import TasarMixinLegacy

            HyformerClass = type("Hyformer", (TasarMixinLegacy, cls), {})
            return HyformerClass(**init_kwargs)

        elif generator_type == "gumbeldore":
            from joint_improvement.generators import GumbeldoreMixin

            HyformerClass = type("Hyformer", (GumbeldoreMixin, cls), {})
            return HyformerClass(**init_kwargs)
        else:
            raise ValueError(
                f"Unknown generator_type '{generator_type}'. Available: 'unconditional', 'tasar', 'tasar_legacy'"
            )
