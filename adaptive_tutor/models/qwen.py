"""Hugging Face loader for the configured Qwen causal language model."""


def load_qwen(model_name="Qwen/Qwen2.5-1.5B", device=None, torch_dtype="auto"):
    """Return (tokenizer, causal LM); downloads/caches weights on first use."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install the model dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    if device is not None:
        model = model.to(device)
    return tokenizer, model
