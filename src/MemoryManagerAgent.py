import copy
import json
from dataclasses import dataclass
from typing import Any, Optional

from src.message.MessageHandeler import LlmMessageHandeler
from src.prompts.MemoryManagerPromptLoader import MemoryManagerPromptLoader


SUPPORTED_PROTOCOLS = {"openai", "anthropic"}


@dataclass
class ToolResultRecord:
    tool_result_id: str
    tool_call_id: Optional[str]
    tool_name: Optional[str]
    tool_input: Any
    original_content: str
    full_history_index: int
    history_index: int
    instruction_full_history_index: int
    instruction_history_index: int
    tool_result_number: int
    content_index: Optional[int] = None
    level3_compacted: bool = False


class MemoryManagerAgent:
    def __init__(
        self,
        model_client,
        protocol: str,
        compact_protocol: Optional[str] = None,
        level3_threshold_chars: int = 500,
        level3_trigger_interval: int = 10,
        level3_recent_keep: int = 5,
        level3_window_tool_results: int = 15,
        level3_max_tokens: int = 4096,
        level3_system_prompt: Optional[str] = None,
        verbose: bool = False,
    ):
        self.model_client = model_client
        self.protocol = self._validate_protocol(protocol, "memory manager")
        self.compact_protocol = self._validate_protocol(
            compact_protocol or self._infer_model_protocol(model_client, self.protocol),
            "memory compact",
        )
        self.compact_message_handler = LlmMessageHandeler(self.compact_protocol)

        self.history: list[dict[str, Any]] = []
        self.full_history: list[dict[str, Any]] = []

        self._init_level3_compaction(
            threshold_chars=level3_threshold_chars,
            trigger_interval=level3_trigger_interval,
            recent_keep=level3_recent_keep,
            window_tool_results=level3_window_tool_results,
            max_tokens=level3_max_tokens,
            system_prompt=level3_system_prompt,
        )

        self._tool_result_records: list[ToolResultRecord] = []
        self._tool_result_counter = 0
        self._current_user_full_history_index: Optional[int] = None
        self._current_user_history_index: Optional[int] = None

        self.verbose = verbose

    def append_user_message(self, message: dict[str, Any]) -> None:
        self._append_to_histories(message)
        self._current_user_full_history_index = len(self.full_history) - 1
        self._current_user_history_index = len(self.history) - 1

    def append_assistant_message(self, message: dict[str, Any]) -> None:
        self._append_to_histories(message)

    def append_tool_result_messages(
        self,
        tool_result_messages: list[dict[str, Any]],
        tool_calls: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        if not tool_result_messages:
            return

        tool_call_lookup = self._build_tool_call_lookup(tool_calls or [])
        if self.protocol == "openai":
            self._append_openai_tool_results(tool_result_messages, tool_call_lookup)
        elif self.protocol == "anthropic":
            self._append_anthropic_tool_results(tool_result_messages, tool_call_lookup)
        else:
            raise ValueError(f"Unsupported memory manager protocol: {self.protocol}")

        self._run_compaction_pipeline()

    def get_history(self) -> list[dict[str, Any]]:
        return self.history

    def _init_level3_compaction(
        self,
        threshold_chars: int,
        trigger_interval: int,
        recent_keep: int,
        window_tool_results: int,
        max_tokens: int,
        system_prompt: Optional[str],
    ) -> None:
        self.level3_threshold_chars = int(threshold_chars)
        self.level3_trigger_interval = int(trigger_interval)
        self.level3_recent_keep = int(recent_keep)
        self.level3_window_tool_results = int(window_tool_results)
        self.level3_max_tokens = int(max_tokens)
        self.level3_system_prompt = system_prompt or MemoryManagerPromptLoader(
            threshold_chars=self.level3_threshold_chars,
            recent_keep_tool_results=self.level3_recent_keep,
            window_tool_results=self.level3_window_tool_results,
        ).load()
        self.level3_message_handeler = self.compact_message_handler
        self._last_level3_trigger_count = 0

    def _append_to_histories(self, message: dict[str, Any]) -> None:
        self.full_history.append(copy.deepcopy(message))
        self.history.append(copy.deepcopy(message))

    def _append_openai_tool_results(
        self,
        tool_result_messages: list[dict[str, Any]],
        tool_call_lookup: dict[str, dict[str, Any]],
    ) -> None:
        for message in tool_result_messages:
            full_index = len(self.full_history)
            history_index = len(self.history)
            self.full_history.append(copy.deepcopy(message))
            self.history.append(copy.deepcopy(message))

            tool_call_id = str(message.get("tool_call_id") or "")
            self._register_tool_result(
                tool_call_id=tool_call_id or None,
                content=message.get("content", ""),
                full_history_index=full_index,
                history_index=history_index,
                content_index=None,
                tool_call=tool_call_lookup.get(tool_call_id, {}),
            )

    def _append_anthropic_tool_results(
        self,
        tool_result_messages: list[dict[str, Any]],
        tool_call_lookup: dict[str, dict[str, Any]],
    ) -> None:
        content: list[dict[str, Any]] = []
        for message in tool_result_messages:
            content.extend(copy.deepcopy(message.get("content", [])))

        full_index = len(self.full_history)
        history_index = len(self.history)
        combined_message = {
            "role": "user",
            "content": content,
        }
        self.full_history.append(copy.deepcopy(combined_message))
        self.history.append(copy.deepcopy(combined_message))

        for content_index, item in enumerate(content):
            if not isinstance(item, dict) or item.get("type") != "tool_result":
                continue
            tool_call_id = str(item.get("tool_use_id") or "")
            self._register_tool_result(
                tool_call_id=tool_call_id or None,
                content=item.get("content", ""),
                full_history_index=full_index,
                history_index=history_index,
                content_index=content_index,
                tool_call=tool_call_lookup.get(tool_call_id, {}),
            )

    def _register_tool_result(
        self,
        tool_call_id: Optional[str],
        content: Any,
        full_history_index: int,
        history_index: int,
        content_index: Optional[int],
        tool_call: dict[str, Any],
    ) -> None:
        self._tool_result_counter += 1
        record = ToolResultRecord(
            tool_result_id=f"tr_{self._tool_result_counter:06d}",
            tool_call_id=tool_call_id,
            tool_name=tool_call.get("name"),
            tool_input=copy.deepcopy(tool_call.get("input")),
            original_content=self._content_to_text(content),
            full_history_index=full_history_index,
            history_index=history_index,
            content_index=content_index,
            instruction_full_history_index=self._current_user_full_history_index or 0,
            instruction_history_index=self._current_user_history_index or 0,
            tool_result_number=self._tool_result_counter,
        )
        self._tool_result_records.append(record)

    def _run_compaction_pipeline(self) -> None:
        self._maybe_run_level3_compact()
        # Future levels should remain explicit, because their triggers/prompts/results differ:
        # self._maybe_run_level2_compact()
        # self._maybe_run_level1_compact()

    def _maybe_run_level3_compact(self) -> None:
        if not self._should_trigger_level3_compact():
            return

        self._last_level3_trigger_count = len(self._tool_result_records)
        candidates = self._collect_level3_candidates()
        if not candidates:
            if self.verbose:
                print("level3 compact skipped: no candidates")
            return

        try:
            if self.verbose:
                print(f"Running level3 compact on {len(candidates)} candidates")
            compactions = self._run_level3_compact_agent(candidates)
            if self.verbose:
                print(f"level3 compactions: {compactions}")
            self._apply_level3_memory_changes(compactions, candidates)
        except Exception as exc:
            if self.verbose:
                print(f"level3 compact failed: {exc}")

    def _should_trigger_level3_compact(self) -> bool:
        total_tool_results = len(self._tool_result_records)
        if self.verbose:
            print(
                f"level3 tool results: {total_tool_results}, "
                f"last trigger: {self._last_level3_trigger_count}, "
                f"interval: {self.level3_trigger_interval}"
            )
        return total_tool_results - self._last_level3_trigger_count >= self.level3_trigger_interval

    def _collect_level3_candidates(self) -> list[ToolResultRecord]:
        if not self._tool_result_records:
            return []

        total_tool_results = len(self._tool_result_records)
        preserve_after = total_tool_results - self.level3_recent_keep
        context_start_index = self._level3_context_start_full_history_index()

        candidates = []
        for record in self._tool_result_records:
            if record.level3_compacted:
                continue
            if record.tool_result_number > preserve_after:
                continue
            if record.full_history_index < context_start_index:
                continue
            if len(record.original_content) <= self.level3_threshold_chars:
                continue
            candidates.append(record)
        return candidates

    def _level3_context_start_full_history_index(self) -> int:
        if len(self._tool_result_records) >= self.level3_window_tool_results:
            anchor = self._tool_result_records[-self.level3_window_tool_results]
            return anchor.instruction_full_history_index
        if self._current_user_full_history_index is not None:
            return self._current_user_full_history_index
        if self._tool_result_records:
            return self._tool_result_records[0].instruction_full_history_index
        return 0

    def _run_level3_compact_agent(
        self,
        candidates: list[ToolResultRecord],
    ) -> list[dict[str, Any]]:
        response_text = self._call_level3_compact_agent(candidates)
        return self._parse_level3_response(response_text)

    def _call_level3_compact_agent(self, candidates: list[ToolResultRecord]) -> str:
        request = self._build_level3_request(candidates)
        handled_message = self.level3_message_handeler.handle(
            self.model_client.stream_response(
                [{"role": "user", "content": request}],
                system=self.level3_system_prompt,
                raw=True,
                max_tokens=self.level3_max_tokens,
                disable_thinking=True,
            )
        )
        return handled_message.content

    def _build_level3_request(self, candidates: list[ToolResultRecord]) -> str:
        context_start = self._level3_context_start_full_history_index()
        payload = {
            "任务": "三级压缩工具结果",
            "输出要求": self._level3_request_requirements(),
            "完整历史上下文起始索引": context_start,
            "完整历史上下文": self._build_level3_context(context_start),
            "待压缩工具结果": [
                self._build_level3_candidate_payload(record)
                for record in candidates
            ],
            "必须返回的JSON格式": {
                "compactions": [
                    {
                        "tool_result_id": "tr_000001",
                        "summary": "简短总结",
                        "key_details": ["具体且有用的细节"],
                    }
                ]
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _level3_request_requirements() -> list[str]:
        return [
            "只返回严格 JSON。",
            "只为待压缩工具结果中列出的 tool_result_id 生成压缩结果。",
            "每个压缩结果都必须包含 summary 和 key_details。",
            "待压缩工具结果列表只提供定位信息；请在完整历史上下文里按 tool_result_id 找到对应原始内容。",
        ]

    @staticmethod
    def _build_level3_candidate_payload(record: ToolResultRecord) -> dict[str, Any]:
        return {
            "tool_result_id": record.tool_result_id,
            "tool_call_id": record.tool_call_id,
            "工具名称": record.tool_name,
            "工具输入": record.tool_input,
            "完整历史索引": record.full_history_index,
            "内容块索引": record.content_index,
            "工具结果序号": record.tool_result_number,
        }

    def _build_level3_context(self, context_start: int) -> list[dict[str, Any]]:
        record_lookup = self._build_full_history_record_lookup()
        context = []
        for full_history_index, message in enumerate(
            self.full_history[context_start:],
            start=context_start,
        ):
            context.append(
                self._sanitize_context_message_for_compaction(
                    message,
                    full_history_index,
                    record_lookup,
                )
            )
        return context

    def _parse_level3_response(self, response_text: str) -> list[dict[str, Any]]:
        text = (response_text or "").strip()
        if not text:
            return []
        if text.startswith("```"):
            text = self._strip_json_code_fence(text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []

        compactions = data.get("compactions") if isinstance(data, dict) else None
        if not isinstance(compactions, list):
            return []
        return [item for item in compactions if isinstance(item, dict)]

    def _apply_level3_memory_changes(
        self,
        compactions: list[dict[str, Any]],
        candidates: list[ToolResultRecord],
    ) -> None:
        candidate_map = {record.tool_result_id: record for record in candidates}
        for item in compactions:
            record = candidate_map.get(item.get("tool_result_id"))
            if not record:
                continue

            normalized = self._normalize_level3_compaction_item(item)
            if normalized is None:
                continue

            summary, details = normalized
            compacted_content = self._format_level3_tool_result(summary, details)
            self._replace_history_tool_result_content(record, compacted_content)
            record.level3_compacted = True

    @staticmethod
    def _normalize_level3_compaction_item(
        item: dict[str, Any],
    ) -> Optional[tuple[str, list[str]]]:
        summary = item.get("summary")
        key_details = item.get("key_details")
        if not isinstance(summary, str) or not summary.strip():
            return None
        if isinstance(key_details, str):
            key_details = [key_details]
        if not isinstance(key_details, list):
            return None

        details = [
            str(detail).strip()
            for detail in key_details
            if str(detail).strip()
        ]
        return summary.strip(), details

    def _sanitize_context_message_for_compaction(
        self,
        message: dict[str, Any],
        full_history_index: int,
        record_lookup: dict[tuple[int, Optional[int]], ToolResultRecord],
    ) -> dict[str, Any]:
        sanitized = copy.deepcopy(message)
        sanitized["完整历史索引"] = full_history_index

        if sanitized.get("role") == "assistant":
            sanitized.pop("reasoning_content", None)
            sanitized.pop("reasoning_details", None)
            sanitized["content"] = self._sanitize_assistant_content_for_compaction(
                sanitized.get("content")
            )

        if self.protocol == "openai" and sanitized.get("role") == "tool":
            record = record_lookup.get((full_history_index, None))
            if record:
                sanitized["tool_result_id"] = record.tool_result_id

        if self.protocol == "anthropic":
            self._annotate_anthropic_tool_results(sanitized, full_history_index, record_lookup)

        return sanitized

    def _annotate_anthropic_tool_results(
        self,
        message: dict[str, Any],
        full_history_index: int,
        record_lookup: dict[tuple[int, Optional[int]], ToolResultRecord],
    ) -> None:
        content = message.get("content")
        if not isinstance(content, list):
            return

        for content_index, item in enumerate(content):
            if not isinstance(item, dict) or item.get("type") != "tool_result":
                continue
            record = record_lookup.get((full_history_index, content_index))
            if record:
                item["tool_result_id"] = record.tool_result_id

    @staticmethod
    def _sanitize_assistant_content_for_compaction(content: Any) -> Any:
        if not isinstance(content, list):
            return content

        sanitized_content = []
        for item in content:
            if not isinstance(item, dict):
                sanitized_content.append(item)
                continue
            if item.get("type") in {"thinking", "redacted_thinking"}:
                continue

            sanitized_item = copy.deepcopy(item)
            sanitized_item.pop("signature", None)
            sanitized_item.pop("thinking", None)
            sanitized_item.pop("data", None)
            sanitized_content.append(sanitized_item)
        return sanitized_content

    def _replace_history_tool_result_content(self, record: ToolResultRecord, content: str) -> None:
        if self.protocol == "openai":
            self.history[record.history_index]["content"] = content
            return

        if self.protocol == "anthropic":
            if record.content_index is None:
                return
            block = self.history[record.history_index]["content"][record.content_index]
            block["content"] = content
            return

        raise ValueError(f"Unsupported memory manager protocol: {self.protocol}")

    @staticmethod
    def _format_level3_tool_result(summary: str, key_details: list[str]) -> str:
        details = "\n".join(f"- {detail}" for detail in key_details) if key_details else "- 无"
        return "\n".join([
            "[LEVEL3_COMPACTED_TOOL_RESULT]",
            "这是压缩后的 tool_result；完整原始内容保留在完整历史中。",
            "内容总结：",
            summary,
            "关键细节详细信息：",
            details,
        ])

    def _build_full_history_record_lookup(self) -> dict[tuple[int, Optional[int]], ToolResultRecord]:
        return {
            (record.full_history_index, record.content_index): record
            for record in self._tool_result_records
        }

    # Compatibility wrappers for the earlier level3 method names.
    def _level3_candidates(self) -> list[ToolResultRecord]:
        return self._collect_level3_candidates()

    def _sanitize_level3_context_message(
        self,
        message: dict[str, Any],
        full_history_index: int,
        record_lookup: dict[tuple[int, Optional[int]], ToolResultRecord],
    ) -> dict[str, Any]:
        return self._sanitize_context_message_for_compaction(
            message,
            full_history_index,
            record_lookup,
        )

    @staticmethod
    def _sanitize_assistant_content_for_level3(content: Any) -> Any:
        return MemoryManagerAgent._sanitize_assistant_content_for_compaction(content)

    def _apply_level3_compactions(
        self,
        compactions: list[dict[str, Any]],
        candidates: list[ToolResultRecord],
    ) -> None:
        self._apply_level3_memory_changes(compactions, candidates)

    @staticmethod
    def _build_tool_call_lookup(tool_calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        lookup = {}
        for tool_call in tool_calls:
            tool_call_id = tool_call.get("id")
            if tool_call_id:
                lookup[str(tool_call_id)] = tool_call
        return lookup

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False)

    @staticmethod
    def _strip_json_code_fence(text: str) -> str:
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()

    @staticmethod
    def _infer_model_protocol(model_client: Any, default: str) -> str:
        model_config = getattr(model_client, "model_config", None)
        if isinstance(model_config, dict) and model_config.get("protocol"):
            return str(model_config["protocol"])

        protocol = getattr(model_client, "protocol", None)
        if protocol:
            return str(protocol)

        return default

    @staticmethod
    def _validate_protocol(protocol: str, label: str) -> str:
        if protocol not in SUPPORTED_PROTOCOLS:
            raise ValueError(f"Unsupported {label} protocol: {protocol}")
        return protocol
