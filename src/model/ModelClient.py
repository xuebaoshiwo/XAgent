import json
from pathlib import Path
from typing import Any, Iterator, Optional

from anthropic import Anthropic
from openai import OpenAI
import yaml


class ModelClient:
    def __init__(self, model_key: Optional[str] = None, config_path: str = "config.yaml"):
        self.model_config = self.load_model_config(config_path, model_key)
        self._client = self._build_client()

    @staticmethod    
    def load_model_config(
        config_path: str = "config.yaml",
        model_key: Optional[str] = None,
    ) -> dict[str, Any]:
        config_file = Path(config_path)
        if not config_file.is_absolute():
            config_file = Path.cwd() / config_file

        if not config_file.exists():
            raise FileNotFoundError(f"Model config file not found: {config_file}")

        with config_file.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        models = config.get("models")
        if not isinstance(models, dict) or not models:
            raise ValueError("Model config must contain a non-empty 'models' mapping.")

        selected_model_key = model_key or config.get("default_model")
        if not selected_model_key:
            raise ValueError("Model config must define 'default_model' or pass model_key.")

        if selected_model_key not in models:
            raise ValueError(f"Model '{selected_model_key}' not found in config.")

        model_config = models[selected_model_key]
        if not isinstance(model_config, dict):
            raise ValueError(f"Model '{selected_model_key}' config must be a mapping.")

        required_fields = ("provider", "protocol", "api_key", "base_url", "model_name")
        missing_fields = [
            field for field in required_fields
            if not model_config.get(field)
        ]
        if missing_fields:
            missing = ", ".join(missing_fields)
            raise ValueError(f"Model '{selected_model_key}' missing required fields: {missing}")

        model_config = {
            **model_config,
            "protocol": ModelClient._normalize_protocol(model_config["protocol"]),
        }

        return {
            "name": selected_model_key,
            **model_config,
        }

    def stream_response(
        self,
        messages: Any,
        system: Optional[str] = None,
        raw: bool = False,
        **kwargs: Any,
    ) -> Iterator[Any]:
        protocol = self.model_config["protocol"]
        messages = self._normalize_messages(messages)
        kwargs = self._merge_default_request_params(kwargs)

        if protocol == "openai":
            yield from self._stream_openai(messages, system=system, raw=raw, **kwargs)
            return

        if protocol == "anthropic":
            yield from self._stream_anthropic(messages, system=system, raw=raw, **kwargs)
            return

        raise ValueError(f"Unsupported model protocol: {protocol}")

    def _stream_openai(
        self,
        messages: list[dict[str, Any]],
        system: Optional[str] = None,
        raw: bool = False,
        **kwargs: Any,
    ) -> Iterator[Any]:
        request_messages = self._with_system_message(messages, system)
        kwargs = self._with_openai_stream_usage(kwargs)
        request_params = self._build_request_params(
            kwargs,
            {
                "model": self.model_config["model_name"],
                "messages": request_messages,
                "stream": True,
            },
        )

        stream = self._client.chat.completions.create(**request_params)
        for chunk in stream:
            if raw:
                yield chunk
                continue

            for choice in self._get_value(chunk, "choices", []) or []:
                delta = self._get_value(choice, "delta", {}) or {}
                content = self._get_value(delta, "content")
                if content:
                    yield content

    def _stream_anthropic(
        self,
        messages: list[dict[str, Any]],
        system: Optional[str] = None,
        raw: bool = False,
        **kwargs: Any,
    ) -> Iterator[Any]:
        system_text, request_messages = self._extract_system_messages(messages, system)
        request_params = self._build_request_params(
            kwargs,
            {
                "model": self.model_config["model_name"],
                "messages": request_messages,
                "stream": True,
                "max_tokens": kwargs.get("max_tokens", self.model_config.get("max_tokens", 4096)),
            },
        )
        if system_text:
            request_params["system"] = system_text

        stream = self._client.messages.create(**request_params)
        for event in stream:
            if raw:
                yield event
                continue

            if self._get_value(event, "type") != "content_block_delta":
                continue

            delta = self._get_value(event, "delta", {}) or {}
            if self._get_value(delta, "type") == "text_delta":
                text = self._get_value(delta, "text")
                if text:
                    yield text

    @staticmethod
    def _with_openai_stream_usage(kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = dict(kwargs)
        stream_options = kwargs.get("stream_options")
        if stream_options is None:
            stream_options = {}
        elif not isinstance(stream_options, dict):
            return kwargs

        stream_options = dict(stream_options)
        stream_options.setdefault("include_usage", True)
        kwargs["stream_options"] = stream_options
        return kwargs

    def _build_client(self) -> Any:
        protocol = self.model_config["protocol"]
        default_headers = self.model_config.get("default_headers")
        client_kwargs = {
            "api_key": self.model_config["api_key"],
            "base_url": self.model_config["base_url"],
        }
        if isinstance(default_headers, dict):
            client_kwargs["default_headers"] = default_headers

        if protocol == "openai":
            return OpenAI(**client_kwargs)

        if protocol == "anthropic":
            return Anthropic(**client_kwargs)

        raise ValueError(f"Unsupported model protocol: {protocol}")

    def _merge_default_request_params(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = dict(kwargs)
        disable_thinking = bool(kwargs.pop("disable_thinking", False))
        merged = {}
        request_params = self.model_config.get("request_params")
        if isinstance(request_params, dict):
            self._merge_request_param_dict(merged, request_params)
        if disable_thinking:
            self._remove_thinking_request_params(merged)
        else:
            self._merge_request_param_dict(merged, self._thinking_request_params())
        self._merge_request_param_dict(merged, kwargs)
        return merged

    @staticmethod
    def _merge_request_param_dict(target: dict[str, Any], source: dict[str, Any]) -> None:
        for key, value in source.items():
            if key == "extra_body" and isinstance(value, dict) and isinstance(target.get(key), dict):
                target[key] = {
                    **target[key],
                    **value,
                }
                continue
            target[key] = value

    def _thinking_request_params(self) -> dict[str, Any]:
        thinking_config = self.model_config.get("thinking")
        if thinking_config is None:
            return {}
        if isinstance(thinking_config, bool):
            thinking_config = {"enabled": thinking_config}
        if not isinstance(thinking_config, dict):
            raise ValueError("Model thinking config must be a boolean or mapping.")

        enabled = bool(thinking_config.get("enabled", True))
        protocol = self.model_config["protocol"]
        if protocol == "anthropic":
            if not enabled:
                return {"thinking": {"type": "disabled"}}
            budget_tokens = int(thinking_config.get("budget_tokens", 16000))
            return {
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": budget_tokens,
                }
            }

        if protocol == "openai":
            field = str(thinking_config.get("openai_field", "thinking"))
            if field == "reasoning_effort":
                return {
                    "reasoning_effort": thinking_config.get("reasoning_effort", "medium")
                    if enabled else "minimal"
                }

            body_value = {"type": "enabled"} if enabled else {"type": "disabled"}
            if enabled and thinking_config.get("budget_tokens") is not None:
                body_value["budget_tokens"] = int(thinking_config["budget_tokens"])
            if enabled and thinking_config.get("keep") is not None:
                body_value["keep"] = thinking_config["keep"]
            return {
                "extra_body": {
                    field: body_value,
                }
            }

        return {}

    @staticmethod
    def _remove_thinking_request_params(params: dict[str, Any]) -> None:
        params.pop("thinking", None)
        params.pop("reasoning_effort", None)
        extra_body = params.get("extra_body")
        if isinstance(extra_body, dict):
            for key in ("thinking", "reasoning", "reasoning_effort"):
                extra_body.pop(key, None)
            if not extra_body:
                params.pop("extra_body", None)

    @staticmethod
    def _normalize_protocol(protocol: str) -> str:
        aliases = {
            "openai": "openai",
            "openai_chat": "openai",
            "anthropic": "anthropic",
            "anthropic_messages": "anthropic",
        }
        protocol = str(protocol).strip().lower()
        if protocol not in aliases:
            raise ValueError(f"Unsupported model protocol: {protocol}")
        return aliases[protocol]

    @staticmethod
    def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]

        if not isinstance(messages, list):
            raise TypeError("messages must be a string or a list of message dictionaries.")

        normalized = []
        for message in messages:
            if not isinstance(message, dict):
                raise TypeError("each message must be a dictionary.")
            if "role" not in message or "content" not in message:
                raise ValueError("each message must contain 'role' and 'content'.")
            normalized.append(dict(message))

        return normalized

    @staticmethod
    def _with_system_message(
        messages: list[dict[str, Any]],
        system: Optional[str],
    ) -> list[dict[str, Any]]:
        if not system:
            return list(messages)

        if messages and messages[0].get("role") == "system":
            return list(messages)

        return [{"role": "system", "content": system}, *messages]

    @staticmethod
    def _extract_system_messages(
        messages: list[dict[str, Any]],
        system: Optional[str],
    ) -> tuple[Optional[str], list[dict[str, Any]]]:
        system_parts = []
        if system:
            system_parts.append(system)

        request_messages = []
        for message in messages:
            if message.get("role") == "system":
                content = message.get("content")
                if isinstance(content, str):
                    system_parts.append(content)
                else:
                    system_parts.append(json.dumps(content, ensure_ascii=False))
                continue
            request_messages.append(message)

        system_text = "\n\n".join(system_parts) if system_parts else None
        return system_text, request_messages

    @staticmethod
    def _build_request_params(
        kwargs: dict[str, Any],
        base_payload: dict[str, Any],
    ) -> dict[str, Any]:
        sdk_params = {"timeout", "extra_query"}
        reserved = {"anthropic_version"}
        payload = dict(base_payload)

        extra_headers = dict(kwargs.get("extra_headers") or {})
        anthropic_version = kwargs.get("anthropic_version")
        if anthropic_version:
            extra_headers.setdefault("anthropic-version", anthropic_version)

        if extra_headers:
            payload["extra_headers"] = extra_headers

        for key, value in kwargs.items():
            if key in reserved or key == "extra_headers" or value is None:
                continue
            if key == "extra_body" and isinstance(value, dict) and isinstance(payload.get("extra_body"), dict):
                payload["extra_body"] = {
                    **payload["extra_body"],
                    **value,
                }
                continue
            payload[key] = value

        for key in sdk_params:
            if key in kwargs and kwargs[key] is not None:
                payload[key] = kwargs[key]
        return payload

    @staticmethod
    def _get_value(source: Any, key: str, default: Any = None) -> Any:
        if isinstance(source, dict):
            return source.get(key, default)
        return getattr(source, key, default)
