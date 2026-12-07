import os

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_state = {"tried": False, "tok": None, "model": None}


def _load():
    if _state["tried"]:
        return
    _state["tried"] = True
    if os.environ.get("USE_STUB") == "1":
        return
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        model.eval()
        _state.update(tok=tok, model=model)
    except Exception as exc:
        print("Language model unavailable, using the deterministic stub:", repr(exc)[:150])


def llm_available():
    _load()
    return _state["model"] is not None


def chat(user, system=None, max_new_tokens=40):
    _load()
    if _state["model"] is None:
        return None
    import torch

    tok, model = _state["tok"], _state["model"]
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()