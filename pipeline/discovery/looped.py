"""Stage-1 residual capture for Inkling 2 Mini.

transformer-lens is not used for the looped model. LoopedResiduals offers the one
method contrastive.py calls, so the ranking code is the same for both models.
"""
from __future__ import annotations


class LoopedResiduals:
    """run_with_cache() over a looped Hugging Face model, for one resid_post hook."""

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    def run_with_cache(self, text: str, *, names_filter: str, return_type=None):
        """(None, {names_filter: residual [1, seq - 1, d_model]}).

        The first token is dropped: its activations are often much larger than the
        rest and would win every max-over-tokens pool.
        """
        import torch
        from vitals_server.inkling import locate, text_config

        layer = int(names_filter.split(".")[1])
        weights_layer, loop_pass = locate(layer, text_config(self.model))
        block = self.model.model.language_model.layers[weights_layer]
        seen = []
        handle = block.register_forward_hook(lambda m, args, out: seen.append(out.detach()))
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < 2:
            raise ValueError(f"text too short to mine: {text!r}")
        try:
            with torch.no_grad():
                self.model(input_ids=torch.tensor([ids], device=self.model.device),
                           use_cache=False)
        finally:
            handle.remove()
        return None, {names_filter: seen[loop_pass][:, 1:].float()}


def load(model_name: str, device: str) -> LoopedResiduals:
    import torch
    from transformers import AutoTokenizer
    from vitals_server.inkling import load_language_model

    model = load_language_model(model_name, torch.bfloat16, device).eval()
    return LoopedResiduals(model, AutoTokenizer.from_pretrained(model_name))
