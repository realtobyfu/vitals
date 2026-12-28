"""Second backend: thinkingmachines/Inkling-2-Mini + a Neuronpedia SAE.

Inkling 2 Mini is a looped transformer. It has 24 layers of weights, and layers
6-17 run three times with shared weights, so a token goes through 48 "unrolled"
layers. SAE layer numbers count those 48. A forward hook on a looped layer fires
once per loop pass, so the backend has to read and steer the right call.

Needs the `inkling` extra (transformers 5), not `gpu`: the two pins conflict, so
use a separate environment. See pipeline/discovery/INKLING.md.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .model import GemmaVitalsModel

MODEL_NAME = "thinkingmachines/Inkling-2-Mini"

END_OF_REPLY = "<|content_model_end_sampling|>"
TEXT = "<|content_text|>"
# Any of these ends a stretch of reply text. The model writes its own message
# headers, because its chat template has no generation prompt.
NOT_TEXT = (
    "<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>",
    "<|content_thinking|>", "<|content_image|>", "<|content_xml|>",
    "<|content_tool_error|>", "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>", "<|end_message|>",
)


def text_config(model: Any) -> Any:
    return model.config.get_text_config()


def locate(layer: int, config: Any) -> tuple[int, int]:
    """Unrolled layer -> (weights layer, 0-based loop pass)."""
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    passes, looped = config.loop_num_passes, end - start
    total = config.num_hidden_layers + (passes - 1) * looped
    if not 0 <= layer < total:
        raise ValueError(f"unrolled layer {layer} is outside 0-{total - 1}")
    if layer < start:
        return layer, 0
    if layer < start + passes * looped:
        return start + (layer - start) % looped, (layer - start) // looped
    return layer - (passes - 1) * looped, 0


def load_language_model(name: str, torch_dtype: Any, device: str) -> Any:
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(
        name, dtype=torch_dtype, device_map=device
    )


class InklingVitalsModel(GemmaVitalsModel):
    """The Gemma backend's hook, steering and streaming, on a looped model."""

    def _load_language_model(self, torch_dtype: Any) -> Any:
        return load_language_model(self.manifest.model, torch_dtype, self.device)

    def _target_layer(self) -> Any:
        weights_layer, self._loop_pass = locate(
            self.manifest.layer, text_config(self.model)
        )
        return self.model.model.language_model.layers[weights_layer]

    def _prompt_ids(self, messages: list[dict]) -> list[int]:
        # Thinking is off, so that a turn is one visible reply, as with Gemma.
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, reasoning_effort="none"
        )

    def _eos_ids(self) -> set[int]:
        return {self.tokenizer.convert_tokens_to_ids(END_OF_REPLY)}

    def _run_model(self, input_ids: Any, past: Any) -> Any:
        return self.model(input_ids=input_ids, cache=past, use_cache=True)

    def _past_of(self, out: Any) -> Any:
        return out.cache

    def _reply_filter(self) -> Callable[[int], bool]:
        """Only what follows <|content_text|>. Thinking would be left out too."""
        text_id = self.tokenizer.convert_tokens_to_ids(TEXT)
        other_ids = {self.tokenizer.convert_tokens_to_ids(t) for t in NOT_TEXT}
        in_text = False

        def is_reply_text(token_id: int) -> bool:
            nonlocal in_text
            if token_id == text_id:
                in_text = True
                return False
            if token_id in other_ids:
                in_text = False
                return False
            return in_text

        return is_reply_text

    def _forward_capture(self, input_ids: Any, past_key_values: Any = None,
                         interventions: Any = ()) -> tuple[Any, Any]:
        out, acts = super()._forward_capture(input_ids, past_key_values, interventions)
        if past_key_values is None:
            # The first token of a sequence often has much larger activations than
            # the rest (SAE card), which would swamp any maximum over tokens.
            acts[:, 0] = 0
        return out, acts
