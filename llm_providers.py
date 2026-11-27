"""Select API credentials and request options from the model name."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"), override=False)


def is_openai_model(model: str) -> bool:
    return model.startswith((
        "openai/", "gpt-", "o1", "o3", "o4", "text-", "davinci", "curie", "babbage", "ada",
    ))


def is_official_deepseek_model(model: str) -> bool:
    return model.startswith("deepseek-") and "/" not in model


def get_client_kwargs(model: str) -> dict:
    if is_official_deepseek_model(model):
        key_name, base_url = "DEEPSEEK_API_KEY_1", "https://api.deepseek.com"
    elif is_openai_model(model):
        key_name, base_url = "OPENAI_API_KEY", "https://api.openai.com/v1"
    else:
        key_name, base_url = "DEEPSEEK_API_KEY_2", "https://openrouter.ai/api/v1"
        # Keep the old key name for existing non-DeepSeek OpenRouter users.
        if not model.startswith("deepseek/") and not os.getenv(key_name):
            key_name = "OPENROUTER_API_KEY"
    api_key = os.getenv(key_name)
    if not api_key or not api_key.strip():
        raise ValueError(f"Set {key_name} for model {model}.")
    return {"api_key": api_key, "base_url": base_url}


def prepare_chat_params(params: dict) -> dict:
    params = dict(params)
    model = params["model"]
    if model.startswith("openai/"):
        params["model"] = model.removeprefix("openai/")
    elif is_official_deepseek_model(model) or model.startswith("deepseek/"):
        extra_body = dict(params.get("extra_body") or {})
        if model.startswith("deepseek/"):
            extra_body.setdefault("reasoning", {"enabled": False})
            provider = dict(extra_body.get("provider") or {})
            provider["require_parameters"] = True
            extra_body["provider"] = provider
        else:
            extra_body.setdefault("thinking", {"type": "disabled"})
            response_format = params.get("response_format") or {}
            if response_format.get("type") == "json_schema":
                # DeepSeek accepts JSON mode; check the schema after generation.
                schema = response_format["json_schema"]["schema"]
                params["response_format"] = {"type": "json_object"}
                params["messages"] = [{
                    "role": "system",
                    "content": "Return only a JSON object that follows this JSON schema: "
                    + json.dumps(schema),
                }, *params["messages"]]
        params["extra_body"] = extra_body
    return params


def validate_chat_response(response, response_format, model: str, top_logprobs=0) -> None:
    if top_logprobs > 0:
        choices = getattr(response, "choices", None)
        logprobs = getattr(choices[0], "logprobs", None) if choices else None
        tokens = getattr(logprobs, "content", None)
        if not tokens or any(not getattr(token, "top_logprobs", None) for token in tokens):
            raise ValueError(f"Model {model} did not return the required token logprobs.")
    if is_official_deepseek_model(model) and (response_format or {}).get("type") == "json_schema":
        from jsonschema import ValidationError, validate

        choices = getattr(response, "choices", None)
        content = getattr(getattr(choices[0], "message", None), "content", None) if choices else None
        if not content:
            raise ValueError("DeepSeek returned no JSON content.")
        try:
            validate(json.loads(content), response_format["json_schema"]["schema"])
        except ValidationError as exc:
            raise ValueError(f"DeepSeek response does not match the JSON schema: {exc.message}") from exc
