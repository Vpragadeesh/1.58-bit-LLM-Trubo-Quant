import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_bitnet(
    model_name: str = "microsoft/bitnet-b1.58-2B-4T-bf16",
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    cache_dir: str = None,
):
    config = AutoConfig.from_pretrained(
        model_name, trust_remote_code=False, cache_dir=cache_dir
    )
    config._auto_map = None

    use_auto = device.startswith("cuda") or device == "auto"
    if use_auto and not torch.cuda.is_available():
        use_auto = False

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        torch_dtype=torch_dtype,
        device_map="auto" if use_auto else None,
        offload_folder="offload" if use_auto else None,
        cache_dir=cache_dir,
        trust_remote_code=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=False, cache_dir=cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # BPE tokenizers must not clean up spaces around punctuation — this is the
    # correct setting and suppresses the noisy warning on every decode call.
    tokenizer.clean_up_tokenization_spaces = False

    model.eval()
    return model, tokenizer


def get_model_device(model):
    """Return the device of the model's first parameter."""
    return next(model.parameters()).device
