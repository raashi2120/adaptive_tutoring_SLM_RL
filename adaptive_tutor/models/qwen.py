"""Hugging Face loader for Qwen, with optional PEFT/LoRA policy adapters."""


def load_qwen(model_name="Qwen/Qwen2.5-1.5B", device=None, torch_dtype="auto",
              lora=None):
    """Return tokenizer and model; optionally freeze base weights and add LoRA."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install the model dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    if lora and lora.get("enabled", True):
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError("Install PEFT to enable configured Qwen LoRA training") from exc
        adapter_config = LoraConfig(
            r=int(lora.get("rank", 8)),
            lora_alpha=int(lora.get("alpha", 16)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=lora.get("target_modules", [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, adapter_config)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if device is not None:
        model = model.to(device)
    return tokenizer, model
