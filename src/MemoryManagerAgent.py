import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from src.message.MessageHandeler import LlmMessageHandeler
from src.model.ModelClient import ModelClient
from src.prompts.MemoryManagerPromptLoader import (
    Level2MemoryManagerPromptLoader,
    MemoryManagerPromptLoader,
)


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
    assistant_full_history_index: Optional[int] = None
    level3_compacted: bool = False


@dataclass
class CheckpointRecord:
    checkpoint_id: str
    source_start_full_history_index: int
    source_end_full_history_index: int
    start_tool_result_number: Optional[int]
    end_tool_result_number: Optional[int]
    description: str
    outcome: str = "completed"
    success_path_and_experience: list[str] = field(default_factory=list)
    failures_and_lessons: list[str] = field(default_factory=list)
    key_lossless_information: list[str] = field(default_factory=list)
    environment_state_changes: list[str] = field(default_factory=list)
    confidence: float = 0.0
    status: str = "closed"


class MemoryManagerAgent:
    def __init__(
        self,
        protocol: str,
        model_client=None,
        compact_protocol: Optional[str] = None,
        config_path: Optional[str] = None,
        memory_model_key: Optional[str] = None,
        level3_model_client=None,
        level3_compact_protocol: Optional[str] = None,
        level2_trigger_interval_tool_results: Optional[int] = None,
        level2_recent_keep_tool_results: int = 15,
        level2_min_candidate_tool_results: int = 3,
        level2_context_usage_ratio: float = 0.5,
        level2_max_context_tokens: Optional[int] = None,
        level2_max_tokens: int = 4096,
        level2_min_confidence: float = 0.75,
        level2_system_prompt: Optional[str] = None,
        level2_enabled: bool = True,
        level3_threshold_chars: int = 500,
        level3_trigger_interval: int = 10,
        level3_context_usage_ratio: float = 0.1,
        level3_max_context_tokens: Optional[int] = None,
        level3_recent_keep: int = 5,
        level3_window_tool_results: int = 15,
        level3_max_tokens: int = 4096,
        level3_system_prompt: Optional[str] = None,
        level3_enabled: bool = True,
        level3_thinking_enabled: bool = False,
        verbose: bool = False,
    ):
        config = self._load_config(config_path)
        level2_config = self._working_memory_section(config, "level2_compact")
        level3_config = self._working_memory_section(config, "level3_compact")

        level2_enabled = bool(level2_config.get("enabled", level2_enabled))
        level3_enabled = bool(level3_config.get("enabled", level3_enabled))
        level3_context_usage_ratio = float(
            level3_config.get("context_usage_ratio", level3_context_usage_ratio)
        )
        level3_threshold_chars = int(
            level3_config.get("threshold_chars", level3_threshold_chars)
        )
        level3_thinking_enabled = bool(
            level3_config.get("thinking_enabled", level3_thinking_enabled)
        )
        if model_client is None:
            model_client = ModelClient(
                model_key=memory_model_key,
                config_path=config_path or "config.yaml",
            )
        level3_model_key = level3_config.get("model") or level3_config.get("model_key")
        if level3_model_client is None and level3_model_key:
            level3_model_client = ModelClient(
                model_key=level3_model_key,
                config_path=config_path,
            )

        self.model_client = model_client
        self.level3_model_client = level3_model_client or model_client
        self.protocol = self._validate_protocol(protocol, "memory manager")
        self.compact_protocol = self._validate_protocol(
            compact_protocol or self._infer_model_protocol(model_client, self.protocol),
            "memory compact",
        )
        self.level3_compact_protocol = self._validate_protocol(
            level3_compact_protocol
            or self._infer_model_protocol(self.level3_model_client, self.compact_protocol),
            "level3 memory compact",
        )
        self.compact_message_handler = LlmMessageHandeler(self.compact_protocol)
        self.level3_message_handeler = LlmMessageHandeler(self.level3_compact_protocol)

        self.full_history: list[dict[str, Any]] = []
        self._full_history_metadata: list[dict[str, Any]] = []
        self._level3_replacements: dict[tuple[int, Optional[int]], str] = {}
        self._latest_llm_token_usage: dict[str, int] = {}
        self._latest_context_input_tokens = 0

        self._init_level2_compaction(
            trigger_interval_tool_results=level2_trigger_interval_tool_results,
            recent_keep_tool_results=level2_recent_keep_tool_results,
            min_candidate_tool_results=level2_min_candidate_tool_results,
            context_usage_ratio=level2_context_usage_ratio,
            max_context_tokens=level2_max_context_tokens,
            max_tokens=level2_max_tokens,
            min_confidence=level2_min_confidence,
            system_prompt=level2_system_prompt,
            enabled=level2_enabled,
        )
        self._init_level3_compaction(
            threshold_chars=level3_threshold_chars,
            trigger_interval=level3_trigger_interval,
            context_usage_ratio=level3_context_usage_ratio,
            max_context_tokens=level3_max_context_tokens,
            recent_keep=level3_recent_keep,
            window_tool_results=level3_window_tool_results,
            max_tokens=level3_max_tokens,
            system_prompt=level3_system_prompt,
            enabled=level3_enabled,
            thinking_enabled=level3_thinking_enabled,
        )

        self._tool_result_records: list[ToolResultRecord] = []
        self._tool_result_records_by_tool_call_id: dict[str, ToolResultRecord] = {}
        self._tool_call_full_history_index: dict[str, int] = {}
        self._tool_call_ids_by_assistant_index: dict[int, set[str]] = {}
        self._tool_result_counter = 0
        self._current_user_full_history_index: Optional[int] = None
        self._current_user_history_index: Optional[int] = None

        self.verbose = verbose

    @staticmethod
    def _load_config(config_path: Optional[str]) -> dict[str, Any]:
        if not config_path:
            return {}
        config_file = Path(config_path)
        if not config_file.is_absolute():
            config_file = Path.cwd() / config_file
        if not config_file.exists():
            return {}
        with config_file.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    @staticmethod
    def _working_memory_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
        working_memory = config.get("working_memory")
        if not isinstance(working_memory, dict):
            return {}
        section = working_memory.get(section_name)
        if not isinstance(section, dict):
            return {}
        return section

    @property
    def history(self) -> list[dict[str, Any]]:
        return self.get_history()

    def append_user_message(self, message: dict[str, Any]) -> None:
        full_index = self._append_to_full_history(message, kind="user_instruction")
        self._current_user_full_history_index = full_index
        self._current_user_history_index = full_index
        self._open_level2_start_full_history_index = full_index + 1

    def append_assistant_message(
        self,
        message: dict[str, Any],
        message_kind: str = "intermediate",
        token_usage: Optional[dict[str, Any]] = None,
    ) -> None:
        self._record_llm_token_usage(token_usage)
        kind = (
            "assistant_final"
            if message_kind == "natural_language"
            else "assistant_intermediate"
        )
        full_index = self._append_to_full_history(message, kind=kind)
        if kind == "assistant_intermediate":
            tool_call_ids = self._extract_assistant_tool_call_ids(message)
            if tool_call_ids:
                self._tool_call_ids_by_assistant_index[full_index] = set(tool_call_ids)
                for tool_call_id in tool_call_ids:
                    self._tool_call_full_history_index[str(tool_call_id)] = full_index

    def _record_llm_token_usage(self, token_usage: Optional[dict[str, Any]]) -> None:
        if not token_usage:
            return

        normalized: dict[str, int] = {}
        for key, value in token_usage.items():
            try:
                normalized[str(key)] = int(value)
            except (TypeError, ValueError):
                continue

        if not normalized:
            return

        self._latest_llm_token_usage = normalized
        effective_input_tokens = self._effective_input_tokens(normalized)
        if effective_input_tokens is not None:
            self._latest_context_input_tokens = effective_input_tokens
            self._record_level3_post_compact_baseline_if_pending(effective_input_tokens)

    @staticmethod
    def _effective_input_tokens(token_usage: dict[str, int]) -> Optional[int]:
        input_token_keys = (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        )
        if not any(key in token_usage for key in input_token_keys):
            return None
        return sum(int(token_usage.get(key, 0)) for key in input_token_keys)

    def _record_level3_post_compact_baseline_if_pending(self, input_tokens: int) -> None:
        if not self._level3_pending_post_compact_baseline:
            return
        self._last_level3_compact_input_tokens = input_tokens
        self._level3_pending_post_compact_baseline = False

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
        return self._materialize_history()

    def _init_level2_compaction(
        self,
        trigger_interval_tool_results: Optional[int],
        recent_keep_tool_results: int,
        min_candidate_tool_results: int,
        context_usage_ratio: float,
        max_context_tokens: Optional[int],
        max_tokens: int,
        min_confidence: float,
        system_prompt: Optional[str],
        enabled: bool,
    ) -> None:
        self.level2_enabled = bool(enabled)
        # Kept for backwards compatibility; level2 now triggers by context usage.
        self.level2_trigger_interval_tool_results = (
            int(trigger_interval_tool_results)
            if trigger_interval_tool_results is not None
            else None
        )
        self.level2_recent_keep_tool_results = int(recent_keep_tool_results)
        self.level2_min_candidate_tool_results = int(min_candidate_tool_results)
        self.level2_context_usage_ratio = float(context_usage_ratio)
        self.level2_max_context_tokens = int(
            max_context_tokens or self._infer_max_context_tokens()
        )
        self.level2_max_tokens = int(max_tokens)
        self.level2_min_confidence = float(min_confidence)
        self.level2_system_prompt = system_prompt or Level2MemoryManagerPromptLoader(
            recent_keep_tool_results=self.level2_recent_keep_tool_results,
            min_candidate_tool_results=self.level2_min_candidate_tool_results,
            context_usage_ratio=self.level2_context_usage_ratio,
            max_context_tokens=self.level2_max_context_tokens,
            min_confidence=self.level2_min_confidence,
        ).load()
        self.level2_message_handeler = self.compact_message_handler
        self._last_level2_trigger_tool_result_count = 0
        self._last_level2_compact_input_tokens = 0
        self._level2_checkpoint_counter = 0
        self._level2_checkpoints: list[CheckpointRecord] = []
        self._open_level2_start_full_history_index: Optional[int] = None

    def _init_level3_compaction(
        self,
        threshold_chars: int,
        trigger_interval: int,
        context_usage_ratio: float,
        max_context_tokens: Optional[int],
        recent_keep: int,
        window_tool_results: int,
        max_tokens: int,
        system_prompt: Optional[str],
        enabled: bool,
        thinking_enabled: bool,
    ) -> None:
        self.level3_enabled = bool(enabled)
        self.level3_thinking_enabled = bool(thinking_enabled)
        self.level3_threshold_chars = int(threshold_chars)
        # Kept for backwards compatibility; level3 now triggers by official API token usage.
        self.level3_trigger_interval = int(trigger_interval)
        self.level3_context_usage_ratio = float(context_usage_ratio)
        self.level3_max_context_tokens = int(
            max_context_tokens or self._infer_max_context_tokens()
        )
        self.level3_recent_keep = int(recent_keep)
        self.level3_window_tool_results = int(window_tool_results)
        self.level3_max_tokens = int(max_tokens)
        self.level3_system_prompt = system_prompt or MemoryManagerPromptLoader(
            threshold_chars=self.level3_threshold_chars,
            recent_keep_tool_results=self.level3_recent_keep,
            window_tool_results=self.level3_window_tool_results,
        ).load()
        self._last_level3_trigger_count = 0
        self._last_level3_compact_input_tokens = 0
        self._last_level3_window_end_full_history_index: Optional[int] = None
        self._level3_pending_post_compact_baseline = False

    def _append_to_full_history(self, message: dict[str, Any], kind: str) -> int:
        full_index = len(self.full_history)
        self.full_history.append(copy.deepcopy(message))
        self._full_history_metadata.append({
            "kind": kind,
            "role": message.get("role"),
        })
        return full_index

    def _append_openai_tool_results(
        self,
        tool_result_messages: list[dict[str, Any]],
        tool_call_lookup: dict[str, dict[str, Any]],
    ) -> None:
        for message in tool_result_messages:
            full_index = self._append_to_full_history(message, kind="tool_result")
            tool_call_id = str(message.get("tool_call_id") or "")
            record = self._register_tool_result(
                tool_call_id=tool_call_id or None,
                content=message.get("content", ""),
                full_history_index=full_index,
                history_index=full_index,
                content_index=None,
                tool_call=tool_call_lookup.get(tool_call_id, {}),
            )
            self._full_history_metadata[full_index]["tool_result_ids"] = [
                record.tool_result_id
            ]

    def _append_anthropic_tool_results(
        self,
        tool_result_messages: list[dict[str, Any]],
        tool_call_lookup: dict[str, dict[str, Any]],
    ) -> None:
        content: list[dict[str, Any]] = []
        for message in tool_result_messages:
            content.extend(copy.deepcopy(message.get("content", [])))

        full_index = self._append_to_full_history(
            {
                "role": "user",
                "content": content,
            },
            kind="tool_result",
        )
        tool_result_ids = []
        for content_index, item in enumerate(content):
            if not isinstance(item, dict) or item.get("type") != "tool_result":
                continue
            tool_call_id = str(item.get("tool_use_id") or "")
            record = self._register_tool_result(
                tool_call_id=tool_call_id or None,
                content=item.get("content", ""),
                full_history_index=full_index,
                history_index=full_index,
                content_index=content_index,
                tool_call=tool_call_lookup.get(tool_call_id, {}),
            )
            tool_result_ids.append(record.tool_result_id)
        self._full_history_metadata[full_index]["tool_result_ids"] = tool_result_ids

    def _register_tool_result(
        self,
        tool_call_id: Optional[str],
        content: Any,
        full_history_index: int,
        history_index: int,
        content_index: Optional[int],
        tool_call: dict[str, Any],
    ) -> ToolResultRecord:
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
            assistant_full_history_index=self._tool_call_full_history_index.get(
                str(tool_call_id)
            ) if tool_call_id else None,
            instruction_full_history_index=self._current_user_full_history_index or 0,
            instruction_history_index=self._current_user_history_index or 0,
            tool_result_number=self._tool_result_counter,
        )
        self._tool_result_records.append(record)
        if tool_call_id:
            self._tool_result_records_by_tool_call_id[str(tool_call_id)] = record
        return record

    def _run_compaction_pipeline(self) -> None:
        self._maybe_run_level3_compact()
        self._maybe_run_level2_compact()
        # Future level1 should stay explicit because its trigger/prompt/result differ.
        # self._maybe_run_level1_compact()

    def _maybe_run_level2_compact(self) -> None:
        if not self._should_trigger_level2_compact():
            return

        candidate_span = self._level2_candidate_span()
        if candidate_span is None:
            if self.verbose:
                print("level2 compact skipped: no candidate span")
            return

        self._last_level2_compact_input_tokens = self._latest_context_input_tokens
        self._last_level2_trigger_tool_result_count = len(self._tool_result_records)
        try:
            checkpoints = self._run_level2_compact_agent(candidate_span)
            if self.verbose:
                print(f"level2 checkpoints: {checkpoints}")
            self._apply_level2_memory_changes(checkpoints, candidate_span)
        except Exception as exc:
            if self.verbose:
                print(f"level2 compact failed: {exc}")

    def _should_trigger_level2_compact(self) -> bool:
        if not self.level2_enabled:
            return False
        candidate_span = self._level2_candidate_span()
        if candidate_span is None:
            return False
        start_tool_number, end_tool_number = self._tool_result_number_range(*candidate_span)
        if start_tool_number is None or end_tool_number is None:
            return False
        if end_tool_number - start_tool_number + 1 < self.level2_min_candidate_tool_results:
            return False

        if self._latest_context_input_tokens <= 0:
            return False

        threshold_tokens = max(1, int(
            self.level2_max_context_tokens * self.level2_context_usage_ratio
        ))
        token_delta = self._latest_context_input_tokens - self._last_level2_compact_input_tokens
        if self.verbose:
            print(
                f"level2 effective input token delta: {token_delta}, "
                f"threshold: {threshold_tokens}, "
                f"max context: {self.level2_max_context_tokens}, "
                f"recent keep tool results: {self.level2_recent_keep_tool_results}, "
                f"raw usage: {self._latest_llm_token_usage}"
            )
        return token_delta >= threshold_tokens

    def _level2_candidate_span(self) -> Optional[tuple[int, int]]:
        if self._open_level2_start_full_history_index is None:
            return None
        if not self._tool_result_records:
            return None

        stable_tool_results = len(self._tool_result_records) - self.level2_recent_keep_tool_results
        if stable_tool_results <= 0:
            return None

        end_record = self._tool_result_records[stable_tool_results - 1]
        start = self._open_level2_start_full_history_index
        end = end_record.full_history_index
        if start > end:
            return None
        return start, end


    def _run_level2_compact_agent(
        self,
        candidate_span: tuple[int, int],
    ) -> list[dict[str, Any]]:
        response_text = self._call_level2_compact_agent(candidate_span)
        return self._parse_level2_response(response_text)

    def _call_level2_compact_agent(self, candidate_span: tuple[int, int]) -> str:
        request = self._build_level2_request(candidate_span)
        handled_message = self.level2_message_handeler.handle(
            self.model_client.stream_response(
                [{"role": "user", "content": request}],
                system=self.level2_system_prompt,
                raw=True,
                max_tokens=self.level2_max_tokens,
                disable_thinking=True,
            )
        )
        return handled_message.content

    def _build_level2_request(self, candidate_span: tuple[int, int]) -> str:
        start, end = candidate_span
        payload = {
            "task": "level2 checkpoint compact",
            "output_requirements": self._level2_request_requirements(),
            "current_user_instruction": self._current_level2_user_instruction(),
            "existing_checkpoint_summaries": [
                self._checkpoint_record_to_payload(record)
                for record in self._level2_checkpoints[-5:]
            ],
            "candidate_span": {
                "source_start_full_history_index": start,
                "source_end_full_history_index": end,
                "context": self._build_level2_context(start, end),
            },
            "unstable_tail_context": self._build_level2_tail_context(end),
            "required_json_schema": {
                "checkpoints": [
                    {
                        "description": "medium-grained closed work stage",
                        "outcome": "completed",
                        "success_path_and_experience": ["successful path or reusable experience"],
                        "failures_and_lessons": ["failed attempts and lessons"],
                        "key_lossless_information": ["verbatim high-fidelity information"],
                        "environment_state_changes": ["environment or repository state changes"],
                        "source_start_full_history_index": start,
                        "source_end_full_history_index": end,
                        "confidence": 0.8,
                    }
                ]
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _level2_request_requirements() -> list[str]:
        return [
            "Return strict JSON only.",
            "The top-level object must contain a checkpoints array; it may be empty.",
            "Each checkpoint must be a medium-grained closed stage, not a single ordinary tool call and not multiple unrelated goals.",
            "Each checkpoint may cover only intermediate assistant/tool interactions from candidate_span.",
            "Do not cover user instructions or final natural-language assistant replies.",
            "Do not split an assistant tool_use/tool_result pair.",
            "source_start_full_history_index and source_end_full_history_index must come from candidate_span.",
            "Each checkpoint must include description, outcome, success_path_and_experience, failures_and_lessons, key_lossless_information, environment_state_changes, and confidence.",
            "outcome must be one of completed, abandoned, partial, failed; use abandoned when the path was given up and the agent switched methods.",
            "key_lossless_information must preserve verbatim facts, paths, commands, code, links, errors, test output, selectors, refs, legal text, IDs, and other high-fidelity information.",
            "A single response may contain multiple checkpoints; they must be ordered and non-overlapping.",
        ]

    def _current_level2_user_instruction(self) -> Optional[dict[str, Any]]:
        if self._current_user_full_history_index is None:
            return None
        return self._sanitize_context_message_for_compaction(
            self.full_history[self._current_user_full_history_index],
            self._current_user_full_history_index,
            self._build_full_history_record_lookup(),
        )

    def _build_level2_context(self, start: int, end: int) -> list[dict[str, Any]]:
        record_lookup = self._build_full_history_record_lookup()
        return [
            self._sanitize_context_message_for_compaction(
                self.full_history[index],
                index,
                record_lookup,
            )
            for index in range(start, end + 1)
        ]

    def _build_level2_tail_context(self, end: int) -> list[dict[str, Any]]:
        record_lookup = self._build_full_history_record_lookup()
        latest = len(self.full_history) - 1
        if end >= latest:
            return []
        tail_start = end + 1
        return [
            self._sanitize_context_message_for_compaction(
                self.full_history[index],
                index,
                record_lookup,
            )
            for index in range(tail_start, latest + 1)
        ]

    def _parse_level2_response(self, response_text: str) -> list[dict[str, Any]]:
        text = (response_text or "").strip()
        if not text:
            return []
        if text.startswith("```"):
            text = self._strip_json_code_fence(text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []

        checkpoints = data.get("checkpoints") if isinstance(data, dict) else None
        if not isinstance(checkpoints, list):
            return []
        return [item for item in checkpoints if isinstance(item, dict)]

    def _apply_level2_memory_changes(
        self,
        checkpoint_items: list[dict[str, Any]],
        candidate_span: tuple[int, int],
    ) -> None:
        accepted: list[CheckpointRecord] = []
        previous_end = candidate_span[0] - 1

        for item in checkpoint_items:
            record = self._build_checkpoint_record(item, candidate_span)
            if record is None:
                continue
            if record.source_start_full_history_index <= previous_end:
                continue
            if not self._is_valid_level2_checkpoint_span(record, candidate_span):
                continue
            accepted.append(record)
            previous_end = record.source_end_full_history_index

        if not accepted:
            return

        self._level2_checkpoints.extend(accepted)
        self._open_level2_start_full_history_index = (
            accepted[-1].source_end_full_history_index + 1
        )

    def _build_checkpoint_record(
        self,
        item: dict[str, Any],
        candidate_span: tuple[int, int],
    ) -> Optional[CheckpointRecord]:
        try:
            start = int(item.get("source_start_full_history_index"))
            end = int(item.get("source_end_full_history_index"))
            confidence = float(item.get("confidence", 0))
        except (TypeError, ValueError):
            return None

        if confidence < self.level2_min_confidence:
            return None

        description = item.get("description")
        if not isinstance(description, str) or not description.strip():
            return None
        outcome = self._normalize_checkpoint_outcome(item.get("outcome"))

        start_tool_number, end_tool_number = self._tool_result_number_range(start, end)
        self._level2_checkpoint_counter += 1
        return CheckpointRecord(
            checkpoint_id=f"cp_{self._level2_checkpoint_counter:06d}",
            source_start_full_history_index=start,
            source_end_full_history_index=end,
            start_tool_result_number=start_tool_number,
            end_tool_result_number=end_tool_number,
            description=description.strip(),
            outcome=outcome,
            success_path_and_experience=self._string_list(
                item.get("success_path_and_experience")
            ),
            failures_and_lessons=self._string_list(item.get("failures_and_lessons")),
            key_lossless_information=self._string_list(
                item.get("key_lossless_information")
            ),
            environment_state_changes=self._string_list(
                item.get("environment_state_changes")
            ),
            confidence=confidence,
        )

    def _is_valid_level2_checkpoint_span(
        self,
        checkpoint: CheckpointRecord,
        candidate_span: tuple[int, int],
    ) -> bool:
        start = checkpoint.source_start_full_history_index
        end = checkpoint.source_end_full_history_index
        if start < candidate_span[0] or end > candidate_span[1] or start > end:
            return False
        if self._span_overlaps_existing_checkpoint(start, end):
            return False

        for index in range(start, end + 1):
            kind = self._full_history_metadata[index]["kind"]
            if kind in {"user_instruction", "assistant_final"}:
                return False

        return self._span_keeps_tool_pairs_whole(start, end)

    def _span_keeps_tool_pairs_whole(self, start: int, end: int) -> bool:
        for assistant_index, tool_call_ids in self._tool_call_ids_by_assistant_index.items():
            assistant_inside = start <= assistant_index <= end
            for tool_call_id in tool_call_ids:
                result = self._tool_result_records_by_tool_call_id.get(str(tool_call_id))
                if not result:
                    continue
                result_inside = start <= result.full_history_index <= end
                if assistant_inside != result_inside:
                    return False
        return True

    def _span_overlaps_existing_checkpoint(self, start: int, end: int) -> bool:
        for checkpoint in self._level2_checkpoints:
            if start <= checkpoint.source_end_full_history_index and end >= checkpoint.source_start_full_history_index:
                return True
        return False

    def _tool_result_number_range(
        self,
        start: int,
        end: int,
    ) -> tuple[Optional[int], Optional[int]]:
        numbers = [
            record.tool_result_number
            for record in self._tool_result_records
            if start <= record.full_history_index <= end
        ]
        if not numbers:
            return None, None
        return min(numbers), max(numbers)

    def _checkpoint_record_to_payload(self, checkpoint: CheckpointRecord) -> dict[str, Any]:
        return {
            "checkpoint_id": checkpoint.checkpoint_id,
            "source_start_full_history_index": checkpoint.source_start_full_history_index,
            "source_end_full_history_index": checkpoint.source_end_full_history_index,
            "description": checkpoint.description,
            "outcome": checkpoint.outcome,
            "success_path_and_experience": checkpoint.success_path_and_experience,
            "failures_and_lessons": checkpoint.failures_and_lessons,
            "key_lossless_information": checkpoint.key_lossless_information,
            "environment_state_changes": checkpoint.environment_state_changes,
        }

    def _maybe_run_level3_compact(self) -> None:
        if not self._should_trigger_level3_compact():
            return

        candidates = self._collect_level3_candidates()
        if not candidates:
            if self.verbose:
                print("level3 compact skipped: no candidates")
            return

        self._last_level3_trigger_count = len(self._tool_result_records)
        window_end = self._current_level3_window_end_full_history_index()
        try:
            if self.verbose:
                print(f"Running level3 compact on {len(candidates)} candidates")
            compactions = self._run_level3_compact_agent(candidates)
            if self.verbose:
                print(f"level3 compactions: {compactions}")
            self._apply_level3_memory_changes(compactions, candidates)
            if any(record.level3_compacted for record in candidates):
                self._level3_pending_post_compact_baseline = True
            self._last_level3_window_end_full_history_index = window_end
        except Exception as exc:
            if self.verbose:
                print(f"level3 compact failed: {exc}")

    def _should_trigger_level3_compact(self) -> bool:
        if not self.level3_enabled:
            return False
        if self._level3_pending_post_compact_baseline:
            if self.verbose:
                print("level3 compact skipped: awaiting post-compact input token baseline")
            return False
        if self._latest_context_input_tokens <= 0:
            return False
        threshold_tokens = max(1, int(
            self.level3_max_context_tokens * self.level3_context_usage_ratio
        ))
        token_delta = self._latest_context_input_tokens - self._last_level3_compact_input_tokens
        if self.verbose:
            print(
                f"level3 effective input token delta: {token_delta}, "
                f"threshold: {threshold_tokens}, "
                f"max context: {self.level3_max_context_tokens}, "
                f"post compact baseline: {self._last_level3_compact_input_tokens}, "
                f"current total input tokens: {self._latest_context_input_tokens}, "
                f"raw usage: {self._latest_llm_token_usage}"
            )
        return token_delta >= threshold_tokens

    def _collect_level3_candidates(self) -> list[ToolResultRecord]:
        if not self._tool_result_records:
            return []

        total_tool_results = len(self._tool_result_records)
        preserve_after = total_tool_results - self.level3_recent_keep
        window_start_index = self._level3_window_start_full_history_index()

        candidates = []
        for record in self._tool_result_records:
            if record.level3_compacted:
                continue
            if record.tool_result_number > preserve_after:
                continue
            if record.full_history_index < window_start_index:
                continue
            if len(record.original_content) <= self.level3_threshold_chars:
                continue
            candidates.append(record)
        return candidates

    def _level3_window_start_full_history_index(self) -> int:
        if self._last_level3_window_end_full_history_index is None:
            return 0
        return self._last_level3_window_end_full_history_index + 1

    def _current_level3_window_end_full_history_index(self) -> int:
        return max(0, len(self.full_history) - 1)

    def _run_level3_compact_agent(
        self,
        candidates: list[ToolResultRecord],
    ) -> list[dict[str, Any]]:
        response_text = self._call_level3_compact_agent(candidates)
        return self._parse_level3_response(response_text)

    def _call_level3_compact_agent(self, candidates: list[ToolResultRecord]) -> str:
        request = self._build_level3_request(candidates)
        handled_message = self.level3_message_handeler.handle(
            self.level3_model_client.stream_response(
                [{"role": "user", "content": request}],
                system=self.level3_system_prompt,
                raw=True,
                max_tokens=self.level3_max_tokens,
                disable_thinking=not self.level3_thinking_enabled,
            )
        )
        return handled_message.content

    def _build_level3_request(self, candidates: list[ToolResultRecord]) -> str:
        context_start = self._level3_window_start_full_history_index()
        instruction_index = (
            candidates[0].instruction_full_history_index
            if candidates
            else None
        )
        payload = {
            "task": "level3 compact tool results",
            "output_requirements": self._level3_request_requirements(),
            "full_history_context_start_index": context_start,
            "full_history_context": self._build_level3_context(
                context_start,
                instruction_index=instruction_index,
            ),
            "tool_results_to_compact": [
                self._build_level3_candidate_payload(record)
                for record in candidates
            ],
            "required_json_schema": {
                "compactions": [
                    {
                        "tool_result_id": "tr_000001",
                        "summary": "short summary",
                        "information": ["verbatim key information or compressed summary"],
                    }
                ]
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _level3_request_requirements() -> list[str]:
        return [
            "只输出严格 JSON。",
            "只能为 tool_results_to_compact 中列出的 tool_result_id 生成 compaction；如果某个 tool_result_id 对应的 tool_result 被判断为 L1，则不可压缩，不能生成 compaction。",
            "每个 compaction 必须包含 summary 和 information。",
            "必须根据系统规则和上下文自行判断每个 tool_result 的保真等级。",
            "使用 full_history_context 根据 tool_result_id 找到每个原始 tool_result。",
        ]

    @staticmethod
    def _build_level3_candidate_payload(record: ToolResultRecord) -> dict[str, Any]:
        return {
            "tool_result_id": record.tool_result_id,
            "tool_call_id": record.tool_call_id,
            "tool_name": record.tool_name,
            "tool_input": record.tool_input,
            "full_history_index": record.full_history_index,
            "content_index": record.content_index,
            "tool_result_number": record.tool_result_number,
        }

    def _build_level3_context(
        self,
        context_start: int,
        instruction_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        record_lookup = self._build_full_history_record_lookup()
        context = []
        if (
            self._last_level3_window_end_full_history_index is not None
            and instruction_index is not None
            and 0 <= instruction_index < context_start
        ):
            context.append(
                self._sanitize_context_message_for_compaction(
                    self.full_history[instruction_index],
                    instruction_index,
                    record_lookup,
                )
            )
            omitted_start = instruction_index + 1
            omitted_end = context_start - 1
            if omitted_start <= omitted_end:
                context.append(
                    self._build_level3_omitted_context_marker(
                        omitted_start,
                        omitted_end,
                    )
                )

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

    @staticmethod
    def _build_level3_omitted_context_marker(start: int, end: int) -> dict[str, Any]:
        return {
            "type": "omitted_context",
            "text": "[省略内容：上一次 level3 compact 窗口中的内容已省略]",
            "reason": "上一次 level3 compact 窗口中的内容已省略。",
            "source_start_full_history_index": start,
            "source_end_full_history_index": end,
        }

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
            self._level3_replacements[(record.full_history_index, record.content_index)] = compacted_content
            record.level3_compacted = True

    @staticmethod
    def _normalize_level3_compaction_item(
        item: dict[str, Any],
    ) -> Optional[tuple[str, list[str]]]:
        summary = item.get("summary")
        information = item.get("information")
        if not isinstance(summary, str) or not summary.strip():
            return None
        if isinstance(information, str):
            information = [information]
        if not isinstance(information, list):
            return None

        information_items = [
            str(item).strip()
            for item in information
            if str(item).strip()
        ]
        return summary.strip(), information_items

    def _materialize_history(self) -> list[dict[str, Any]]:
        checkpoint_by_start = {
            checkpoint.source_start_full_history_index: checkpoint
            for checkpoint in self._level2_checkpoints
        }
        covered_indexes = self._level2_covered_full_history_indexes()
        materialized = []
        index = 0
        while index < len(self.full_history):
            checkpoint = checkpoint_by_start.get(index)
            if checkpoint:
                materialized.append(self._build_level2_checkpoint_message(checkpoint))
                index = checkpoint.source_end_full_history_index + 1
                continue
            if index in covered_indexes:
                index += 1
                continue

            materialized.append(self._materialize_message(index))
            index += 1
        return materialized

    def _materialize_message(self, full_history_index: int) -> dict[str, Any]:
        message = copy.deepcopy(self.full_history[full_history_index])
        if self.protocol == "openai" and message.get("role") == "tool":
            replacement = self._level3_replacements.get((full_history_index, None))
            if replacement is not None:
                message["content"] = replacement
        elif self.protocol == "anthropic":
            content = message.get("content")
            if isinstance(content, list):
                for content_index, item in enumerate(content):
                    if not isinstance(item, dict) or item.get("type") != "tool_result":
                        continue
                    replacement = self._level3_replacements.get((full_history_index, content_index))
                    if replacement is not None:
                        item["content"] = replacement
        return message

    def _level2_covered_full_history_indexes(self) -> set[int]:
        covered = set()
        for checkpoint in self._level2_checkpoints:
            covered.update(range(
                checkpoint.source_start_full_history_index,
                checkpoint.source_end_full_history_index + 1,
            ))
        return covered

    def _build_level2_checkpoint_message(self, checkpoint: CheckpointRecord) -> dict[str, Any]:
        content = self._format_level2_checkpoint(checkpoint)
        if self.protocol == "openai":
            return {
                "role": "system",
                "content": content,
            }
        return {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": content,
                }
            ],
        }

    @staticmethod
    def _format_level2_checkpoint(checkpoint: CheckpointRecord) -> str:
        return "\n".join([
            f"[LEVEL2_CHECKPOINT {checkpoint.checkpoint_id}]",
            f"source_span: full:{checkpoint.source_start_full_history_index}..{checkpoint.source_end_full_history_index}",
            "description:",
            checkpoint.description,
            "outcome:",
            checkpoint.outcome,
            "success_path_and_experience:",
            MemoryManagerAgent._format_bullets(checkpoint.success_path_and_experience),
            "failures_and_lessons:",
            MemoryManagerAgent._format_bullets(checkpoint.failures_and_lessons),
            "key_lossless_information:",
            MemoryManagerAgent._format_bullets(checkpoint.key_lossless_information),
            "environment_state_changes:",
            MemoryManagerAgent._format_bullets(checkpoint.environment_state_changes),
        ])

    @staticmethod
    def _format_bullets(items: list[str]) -> str:
        if not items:
            return "- none"
        return "\n".join(f"- {item}" for item in items)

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

    @staticmethod
    def _format_level3_tool_result(summary: str, information: list[str]) -> str:
        details = "\n".join(f"- {item}" for item in information) if information else "- none"
        return "\n".join([
            "[LEVEL3_COMPACTED_TOOL_RESULT]",
            "This is a compacted tool_result; the full original content is preserved in full_history.",
            "summary:",
            summary,
            "information:",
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
    def _string_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @staticmethod
    def _normalize_checkpoint_outcome(value: Any) -> str:
        outcome = str(value or "completed").strip().lower()
        aliases = {
            "success": "completed",
            "succeeded": "completed",
            "complete": "completed",
            "completed": "completed",
            "abandon": "abandoned",
            "abandoned": "abandoned",
            "gave_up": "abandoned",
            "redirected": "abandoned",
            "partial": "partial",
            "partially_completed": "partial",
            "failed": "failed",
            "failure": "failed",
        }
        return aliases.get(outcome, "completed")

    @staticmethod
    def _extract_assistant_tool_call_ids(message: dict[str, Any]) -> list[str]:
        tool_call_ids = []
        for tool_call in message.get("tool_calls") or []:
            tool_call_id = tool_call.get("id")
            if tool_call_id:
                tool_call_ids.append(str(tool_call_id))

        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("id"):
                    tool_call_ids.append(str(item["id"]))
        return tool_call_ids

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

    def _infer_max_context_tokens(self) -> int:
        model_config = getattr(self.model_client, "model_config", None)
        if isinstance(model_config, dict):
            for key in (
                "max_context_tokens",
                "context_window",
                "context_length",
                "input_token_limit",
                "max_input_tokens",
            ):
                value = model_config.get(key)
                if value:
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        continue
        return 128000

    @staticmethod
    def _validate_protocol(protocol: str, label: str) -> str:
        if protocol not in SUPPORTED_PROTOCOLS:
            raise ValueError(f"Unsupported {label} protocol: {protocol}")
        return protocol
