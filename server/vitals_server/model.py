"""Real backend: google/gemma-3-4b-it + Gemma Scope layer-17 residual SAE.

A forward hook on layer 17 encodes the residual stream with a *sliced* SAE
encoder (only the tracked feature columns from contracts/features.json — one
small matmul plus an index), records pre-intervention activations, and
optionally applies steering interventions before the residual flows onward.

Requests may overlap: one forward pass runs at a time, and streams interleave
between tokens. Each pass carries its own steering, and none is kept after it.

Heavy dependencies (torch / transformers / sae_lens) are imported lazily so
this module can be imported without a GPU environment.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from .manifest import Manifest, load_manifest
from .steering import apply_intervention
from .types import (
    GenerationStream,
    GenToken,
    Intervention,
    PromptToken,
    log_interventions,
    normalize_interventions,
)

ACT_ROUND = 2  # decimal places for reported activations
ACT_EPS = 0.005  # below this a rounded activation is treated as zero (sparse maps)


def _token_pieces(tokenizer: Any, ids: list[int]) -> list[str]:
    """Detokenize `ids` into text pieces whose concatenation reproduces
    tokenizer.decode(ids). Uses incremental decoding so multi-byte/sentencepiece
    boundaries are handled correctly."""
    pieces: list[str] = []
    prev = ""
    for n in range(1, len(ids) + 1):
        cur = tokenizer.decode(ids[:n], skip_special_tokens=False)
        pieces.append(cur[len(prev):])
        prev = cur
    return pieces


@dataclass
class _TrackedSae:
    """Sliced encoder/decoder parameters for the tracked features only."""

    w_enc: Any  # (d_model, k)
    b_enc: Any  # (k,)
    threshold: Any | None  # (k,) for JumpReLU SAEs, else None
    directions: Any  # (k, d_model) decoder rows
    b_dec: Any | None  # (d_model,) if the SAE subtracts b_dec before encoding

    def encode(self, resid: Any) -> Any:
        """Post-ReLU tracked-feature activations, shape (..., k)."""
        import torch

        x = resid.to(self.w_enc.dtype)
        if self.b_dec is not None:
            x = x - self.b_dec
        pre = x @ self.w_enc + self.b_enc
        if self.threshold is not None:  # JumpReLU: act = pre * 1[pre > threshold]
            return pre * (pre > self.threshold)
        return torch.relu(pre)


def tracked_sae(sae: Any, indices: list[int]) -> _TrackedSae:
    """Slice a SAELens SAE to `indices`, keeping its own input convention.

    Every SAE has a b_dec, but only some subtract it before encoding. Gemma Scope
    SAEs do not (apply_b_dec_to_input is False), so subtracting it there would
    give activations that differ from the ones discovery ranked.
    """
    import torch

    idx = torch.tensor(indices, device=sae.W_enc.device)
    return _TrackedSae(
        w_enc=sae.W_enc[:, idx].detach().clone(),
        b_enc=sae.b_enc[idx].detach().clone(),
        threshold=(
            sae.threshold[idx].detach().clone() if hasattr(sae, "threshold") else None
        ),
        directions=sae.W_dec[idx].detach().clone(),
        b_dec=sae.b_dec.detach().clone() if sae.cfg.apply_b_dec_to_input else None,
    )


@dataclass
class _ForwardContext:
    """What one forward pass tells the hook, and what the hook hands back."""

    interventions: Sequence[Intervention]
    acts: Any = None  # (b, s, k) PRE-intervention


def _decoder_layers(model):
    """Locate the decoder layer list across HF architectures.

    Text-only checkpoints expose `model.layers`; multimodal Gemma 3 wraps the
    text stack (`language_model.layers` or `model.language_model.layers`
    depending on the transformers version).
    """
    for path in ("model.layers", "language_model.layers",
                 "model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError(f"could not locate decoder layers on {type(model).__name__}")


class GemmaVitalsModel:
    """ModelBackend implementation over HF transformers + SAELens."""

    is_synthetic = False

    def __init__(
        self,
        manifest: Manifest | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
    ) -> None:
        import torch
        from sae_lens import SAE
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.manifest = manifest or load_manifest()
        self.device = device
        torch_dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(self.manifest.model)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.manifest.model, torch_dtype=torch_dtype, device_map=device
        )
        self.model.eval()

        sae = SAE.from_pretrained(
            release=self.manifest.sae_release, sae_id=self.manifest.sae_id
        )
        # sae_lens >= 5 returns the SAE directly; some versions return a tuple.
        if isinstance(sae, tuple):
            sae = sae[0]
        sae = sae.to(device)

        self._sae = tracked_sae(sae, self.manifest.sae_indices)
        del sae

        self._attach(_decoder_layers(self.model)[self.manifest.layer])

    def _attach(self, layer_module: Any) -> None:
        """Hook the layer whose residual stream the SAE reads."""
        self._layer_module = layer_module
        # Per-forward state read by the hook. Only _forward_capture sets it, for
        # one pass at a time under the lock; between passes it is None.
        self._forward_lock = threading.Lock()
        self._context: _ForwardContext | None = None
        self._hook_handle = self._layer_module.register_forward_hook(self._hook)

    # ---------------------------------------------------------------- hook --

    def _hook(self, module: Any, inputs: Any, output: Any) -> Any:
        """Capture tracked activations at layer-17 resid_post; optionally steer."""
        context = self._context
        if context is None:  # not one of our forward passes
            return output
        hidden = output[0] if isinstance(output, tuple) else output  # (b, s, d)
        acts = self._sae.encode(hidden)  # (b, s, k) PRE-intervention
        context.acts = acts.detach().float().cpu()

        if not context.interventions:
            return output

        steered = hidden
        for iv in context.interventions:
            k = self.manifest.feature_ids.index(iv.feature_id)
            steered = apply_intervention(
                steered, acts[..., k], self._sae.directions[k], iv.mode, iv.value
            )
        if isinstance(output, tuple):
            return (steered,) + tuple(output[1:])
        return steered

    # ------------------------------------------------------------- helpers --

    def _sparse_acts(self, row: Any) -> dict[str, float]:
        """Convert one (k,) activation vector to a sparse featureId -> float map."""
        out: dict[str, float] = {}
        for fid, val in zip(self.manifest.feature_ids, row.tolist()):
            v = round(float(val), ACT_ROUND)
            if v > ACT_EPS:
                out[fid] = v
        return out

    def _forward_capture(
        self,
        input_ids: Any,
        past_key_values: Any = None,
        interventions: Sequence[Intervention] = (),
    ) -> tuple[Any, Any]:
        """Run one forward pass, steered by `interventions`. Returns the model
        output and the (b, s, k) activations captured at the new positions."""
        import torch

        with self._forward_lock, torch.no_grad():
            context = self._context = _ForwardContext(interventions)
            try:
                out = self.model(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            finally:
                self._context = None
        return out, context.acts

    # ------------------------------------------------------------ interface --

    def encode_text(self, text: str) -> list[PromptToken]:
        import torch

        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            return []
        _, captured = self._forward_capture(torch.tensor([ids], device=self.device))
        acts = captured[0]  # (s, k)
        pieces = _token_pieces(self.tokenizer, ids)
        return [
            PromptToken(t=piece, acts=self._sparse_acts(acts[i]))
            for i, piece in enumerate(pieces)
        ]

    def generate(
        self,
        messages: list[dict],
        *,
        intervention: Intervention | Sequence[Intervention] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> GenerationStream:
        import torch

        interventions = tuple(normalize_interventions(intervention))
        if interventions:
            log_interventions(interventions, self.manifest.layer)

        prompt_ids: list[int] = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        input_ids = torch.tensor([prompt_ids], device=self.device)

        # Prompt forward: capture prompt vitals, no steering on the prompt.
        out, captured = self._forward_capture(input_ids)
        prompt_acts = captured[0]  # (s, k)
        prompt_pieces = _token_pieces(self.tokenizer, prompt_ids)
        prompt_tokens = [
            PromptToken(t=piece, acts=self._sparse_acts(prompt_acts[i]))
            for i, piece in enumerate(prompt_pieces)
        ]

        def _sample(logits: Any) -> int:
            if temperature <= 0:
                return int(logits.argmax(dim=-1).item())
            probs = torch.softmax(logits / temperature, dim=-1)
            return int(torch.multinomial(probs, num_samples=1).item())

        eos_ids = {self.tokenizer.eos_token_id}
        end_of_turn = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if end_of_turn is not None and end_of_turn >= 0:
            eos_ids.add(end_of_turn)

        def _stream() -> Iterator[GenToken]:
            past = out.past_key_values
            next_id = _sample(out.logits[0, -1])
            generated: list[int] = []
            prev_text = ""
            for index in range(max_tokens):
                if next_id in eos_ids:
                    break
                generated.append(next_id)
                # Steering applies at every generated token position.
                step, captured = self._forward_capture(
                    torch.tensor([[next_id]], device=self.device),
                    past_key_values=past,
                    interventions=interventions,
                )
                past = step.past_key_values
                acts_row = captured[0, -1]  # PRE-intervention
                cur_text = self.tokenizer.decode(generated, skip_special_tokens=False)
                piece, prev_text = cur_text[len(prev_text):], cur_text
                yield GenToken(index=index, t=piece, acts=self._sparse_acts(acts_row))
                next_id = _sample(step.logits[0, -1])

        return GenerationStream(prompt_tokens=prompt_tokens, tokens=_stream())
