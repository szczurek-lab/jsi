"""Unconditional sequence generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .generator import GeneratorMixin

if TYPE_CHECKING:
    from jsi.hyformer.model import Hyformer


class UnconditionalGeneratorMixin(GeneratorMixin):
    """Unconditional sequence generation mixin."""

    def _sample_token(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample next token from logits.

        Parameters
        ----------
        logits : torch.Tensor
            Logits tensor of shape [B, vocab_size].
        temperature : float, default=1.0
            Temperature for unconditional generation. Lower values make the distribution more peaked.
        top_k : int | None, default=None
            If provided, only sample from top-k tokens.
        top_p : float | None, default=None
            If provided, use nucleus (top-p) unconditional generation. Should be in (0, 1].
        generator : torch.Generator | None, default=None
            Random number generator for reproducible unconditional generation. If None, uses default random state.

        Returns
        -------
        torch.Tensor
            Sampled token IDs of shape [B].
        """
        logits = self._transform_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        probs = self._compute_probs(logits)
        next_tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return next_tokens

    def generate(
        self,
        prefix_input_ids: torch.LongTensor,
        max_sequence_length: int,
        eos_token_id: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.LongTensor:
        """Generate sequences using unconditional generation.

        Parameters
        ----------
        prefix_input_ids : torch.LongTensor
            Input token IDs of shape [B, T] where B is batch size and T is sequence length.
        max_sequence_length : int
            Maximum number of new tokens to generate.
        eos_token_id : int
            End-of-sequence token ID. Generation stops when this token is generated.
        temperature : float, default=1.0
            Unconditional generation temperature. Lower values make the distribution more peaked.
        top_k : int | None, default=None
            If provided, only sample from top-k tokens.
        top_p : float | None, default=None
            If provided, use nucleus (top-p) unconditional generation. Should be in (0, 1].
        generator : torch.Generator | None, default=None
            Random number generator for reproducible generation. If None, uses default random state.

        Returns
        -------
        torch.LongTensor
            Generated sequences of shape [B, T + max_sequence_length].
        """
        # Ensure model is in eval mode for inference
        was_training = self.training
        self.eval()

        try:
            batch_size = prefix_input_ids.shape[0]
            device = prefix_input_ids.device

            # Track generated sequences and whether each is finished
            generated = prefix_input_ids.clone()
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

            for _ in range(max_sequence_length):
                # Get logits for next token
                logits = self._get_model_logits(generated)

                # Sample next token
                next_tokens = self._sample_token(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                )

                # Update generated sequences
                generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)

                # Check for EOS tokens
                if eos_token_id is not None:
                    finished = finished | (next_tokens == eos_token_id)
                    if finished.all():
                        break

            return generated
        finally:
            # Restore original training mode
            if was_training:
                self.train()

    @torch.inference_mode()
    def _get_model_logits(self: Hyformer, input_ids: torch.LongTensor) -> tuple[torch.FloatTensor, list | None]:
        """Get model logits for next token prediction.

        Works with Hyformer and other backbone models that follow the same interface.

        Parameters
        ----------
        input_ids : torch.LongTensor
            Input token IDs of shape [B, T].

        Returns
        -------
        tuple[torch.FloatTensor, list | None]
            Tuple containing:
            - Logits tensor of shape [B, vocab_size] for the next token
            - Updated KV caches (or None if not using cache)
        """
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=None,
            task="lm",
        )
        logits = outputs.logits  # [B, T, vocab_size] or [B, vocab_size]

        # Handle both [B, T, vocab_size] and [B, vocab_size] shapes
        if logits.dim() == 3:
            logits = logits[:, -1, :]  # [B, T, vocab_size] -> [B, vocab_size]

        return logits
