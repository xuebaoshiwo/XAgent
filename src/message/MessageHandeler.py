import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LlmHandledMessage:
    kind: str
    assistant_message: dict
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class UserMessageHandeler:
    def __init__(self, protocal: str):
        self.protocal = protocal

    def handle(self, user_input: Any) -> dict:
        if isinstance(user_input, dict):
            return user_input
        return {
            "role": "user",
            "content": str(user_input),
        }


class LlmMessageHandeler:
    def __init__(self, protocal: str):
        self.protocal = protocal

    def handle(self, stream) -> LlmHandledMessage:
        if self.protocal == "openai":
            return self._handle_openai_stream(stream)
        if self.protocal == "anthropic":
            return self._handle_anthropic_stream(stream)
        raise ValueError(f"Unsupported LLM protocol: {self.protocal}")

    def _handle_openai_stream(self, stream) -> LlmHandledMessage:
        text_parts = []
        reasoning_content_parts = []
        reasoning_details = []
        tool_call_parts = {}

        for chunk in stream:
            choices = self._get_value(chunk, "choices", []) or []
            for choice in choices:
                delta = self._get_value(choice, "delta", {}) or {}

                content = self._get_value(delta, "content")
                if content:
                    text_parts.append(content)

                reasoning_content = self._get_value(delta, "reasoning_content")
                if reasoning_content:
                    reasoning_content_parts.append(reasoning_content)

                reasoning = self._get_value(delta, "reasoning")
                if isinstance(reasoning, str) and reasoning:
                    reasoning_content_parts.append(reasoning)

                delta_reasoning_details = self._get_value(delta, "reasoning_details")
                if isinstance(delta_reasoning_details, list):
                    reasoning_details.extend(delta_reasoning_details)
                elif delta_reasoning_details:
                    reasoning_details.append(delta_reasoning_details)

                for tool_call in self._get_value(delta, "tool_calls", []) or []:
                    index = self._get_value(tool_call, "index", len(tool_call_parts))
                    part = tool_call_parts.setdefault(
                        index,
                        {
                            "id": None,
                            "type": "function",
                            "function": {
                                "name": "",
                                "arguments": "",
                            },
                        },
                    )

                    tool_id = self._get_value(tool_call, "id")
                    tool_type = self._get_value(tool_call, "type")
                    function = self._get_value(tool_call, "function", {}) or {}
                    function_name = self._get_value(function, "name")
                    arguments = self._get_value(function, "arguments")

                    if tool_id:
                        part["id"] = tool_id
                    if tool_type:
                        part["type"] = tool_type
                    if function_name:
                        part["function"]["name"] += function_name
                    if arguments:
                        part["function"]["arguments"] += arguments

        text = "".join(text_parts)
        assistant_message = {
            "role": "assistant",
            "content": text,
        }
        reasoning_content_text = "".join(reasoning_content_parts)
        if reasoning_content_text:
            assistant_message["reasoning_content"] = reasoning_content_text
        if reasoning_details:
            assistant_message["reasoning_details"] = reasoning_details

        if not tool_call_parts:
            return LlmHandledMessage(
                kind="natural_language",
                assistant_message=assistant_message,
                content=text,
            )

        tool_calls = []
        assistant_tool_calls = []
        for index in sorted(tool_call_parts):
            raw_tool_call = tool_call_parts[index]
            arguments = raw_tool_call["function"]["arguments"]
            parsed_input, parse_error = self._parse_json_arguments(arguments)

            assistant_tool_calls.append(raw_tool_call)
            tool_calls.append({
                "id": raw_tool_call["id"],
                "name": raw_tool_call["function"]["name"],
                "input": parsed_input,
                "parse_error": parse_error,
                "raw_arguments": arguments,
            })

        return LlmHandledMessage(
            kind="tool_calls",
            assistant_message={
                **assistant_message,
                "content": text or None,
                "tool_calls": assistant_tool_calls,
            },
            content=text,
            tool_calls=tool_calls,
        )

    def _handle_anthropic_stream(self, stream) -> LlmHandledMessage:
        content_blocks = {}
        ignored_block_indexes = set()

        for event in stream:
            event_type = self._get_value(event, "type")
            index = self._get_value(event, "index")

            if event_type == "content_block_start":
                content_block = self._get_value(event, "content_block", {}) or {}
                block_type = self._get_value(content_block, "type")

                if block_type == "text":
                    content_blocks[index] = {
                        "type": "text",
                        "text": self._get_value(content_block, "text", "") or "",
                    }
                elif block_type == "tool_use":
                    content_blocks[index] = {
                        "type": "tool_use",
                        "id": self._get_value(content_block, "id"),
                        "name": self._get_value(content_block, "name"),
                        "input": self._get_value(content_block, "input", {}) or {},
                        "_partial_json": "",
                    }
                elif block_type == "thinking":
                    content_blocks[index] = {
                        "type": "thinking",
                        "thinking": self._get_value(content_block, "thinking", "") or "",
                        "signature": self._get_value(content_block, "signature", "") or "",
                    }
                elif block_type == "redacted_thinking":
                    content_blocks[index] = {
                        "type": "redacted_thinking",
                        "data": self._get_value(content_block, "data", "") or "",
                    }
                else:
                    ignored_block_indexes.add(index)

            elif event_type == "content_block_delta" and index not in ignored_block_indexes:
                delta = self._get_value(event, "delta", {}) or {}
                delta_type = self._get_value(delta, "type")
                block = content_blocks.setdefault(index, {"type": "text", "text": ""})

                if delta_type == "text_delta":
                    block["text"] = block.get("text", "") + (self._get_value(delta, "text", "") or "")
                elif delta_type == "input_json_delta":
                    block["_partial_json"] = block.get("_partial_json", "") + (
                        self._get_value(delta, "partial_json", "") or ""
                    )
                elif delta_type == "thinking_delta":
                    block["thinking"] = block.get("thinking", "") + (
                        self._get_value(delta, "thinking", "") or ""
                    )
                elif delta_type == "signature_delta":
                    block["signature"] = block.get("signature", "") + (
                        self._get_value(delta, "signature", "") or ""
                    )

        assistant_content = []
        tool_calls = []
        text_parts = []

        for index in sorted(content_blocks):
            block = content_blocks[index]
            if block["type"] == "text":
                text = block.get("text", "")
                if text:
                    assistant_content.append({
                        "type": "text",
                        "text": text,
                    })
                    text_parts.append(text)
                continue

            if block["type"] == "tool_use":
                partial_json = block.pop("_partial_json", "")
                parsed_input, parse_error = self._parse_json_arguments(partial_json)
                if partial_json:
                    block["input"] = parsed_input

                assistant_content.append(block)
                tool_calls.append({
                    "id": block["id"],
                    "name": block["name"],
                    "input": block.get("input") or {},
                    "parse_error": parse_error,
                    "raw_arguments": partial_json,
                })
                continue

            if block["type"] == "thinking":
                thinking_block = {
                    "type": "thinking",
                    "thinking": block.get("thinking", ""),
                }
                if block.get("signature"):
                    thinking_block["signature"] = block["signature"]
                assistant_content.append(thinking_block)
                continue

            if block["type"] == "redacted_thinking":
                assistant_content.append({
                    "type": "redacted_thinking",
                    "data": block.get("data", ""),
                })

        text = "".join(text_parts)
        if not assistant_content:
            assistant_content = [{"type": "text", "text": text}]

        if not tool_calls:
            return LlmHandledMessage(
                kind="natural_language",
                assistant_message={
                    "role": "assistant",
                    "content": assistant_content,
                },
                content=text,
            )

        return LlmHandledMessage(
            kind="tool_calls",
            assistant_message={
                "role": "assistant",
                "content": assistant_content,
            },
            content=text,
            tool_calls=tool_calls,
        )

    @staticmethod
    def _parse_json_arguments(arguments: Any):
        if isinstance(arguments, dict):
            return arguments, None
        if arguments is None:
            return {}, None

        arguments = str(arguments)
        if not arguments.strip():
            return {}, None

        try:
            return json.loads(arguments), None
        except json.JSONDecodeError as exc:
            return {}, str(exc)

    @staticmethod
    def _get_value(source: Any, key: str, default: Any = None) -> Any:
        if isinstance(source, dict):
            return source.get(key, default)
        return getattr(source, key, default)
