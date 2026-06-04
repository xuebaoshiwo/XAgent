import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.MemoryManagerAgent import MemoryManagerAgent
from src.prompts.MemoryManagerPromptLoader import MemoryManagerPromptLoader


class FakeModelClient:
    def __init__(self, protocol, response_text, usage=None):
        self.protocol = protocol
        self.model_config = {"protocol": protocol}
        self.response_text = response_text
        self._response_queue = list(response_text) if isinstance(response_text, list) else None
        self.usage = usage or {"input_tokens": 1000, "output_tokens": 10}
        self.calls = []

    def stream_response(self, messages, system=None, raw=False, **kwargs):
        response_text = self._next_response()
        self.calls.append({
            "messages": messages,
            "system": system,
            "raw": raw,
            "kwargs": kwargs,
        })
        if self.protocol == "openai":
            yield {
                "choices": [
                    {
                        "delta": {
                            "content": response_text,
                        }
                    }
                ]
            }
            yield {
                "choices": [],
                "usage": {
                    "prompt_tokens": self.usage.get("input_tokens", 1000),
                    "completion_tokens": self.usage.get("output_tokens", 10),
                    "total_tokens": self.usage.get("total_tokens", 1010),
                },
            }
            return

        yield {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": self.usage.get("input_tokens", 1000),
                    "output_tokens": 0,
                },
            },
        }
        yield {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "text",
                "text": "",
            },
        }
        yield {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "text_delta",
                "text": response_text,
            },
        }
        yield {
            "type": "message_delta",
            "delta": {
                "usage": {
                    "output_tokens": self.usage.get("output_tokens", 10),
                },
            },
        }

    def _next_response(self):
        if self._response_queue is None:
            return self.response_text
        if self._response_queue:
            return self._response_queue.pop(0)
        return json.dumps({"compactions": [], "checkpoints": []})


def make_manager(protocol, response_text):
    return MemoryManagerAgent(
        model_client=FakeModelClient(protocol, response_text),
        protocol=protocol,
        level3_system_prompt="test compact system prompt",
    )


class MemoryManagerAgentTest(unittest.TestCase):
    def test_working_memory_config_is_loaded_by_memory_manager(self):
        config_text = """
working_memory:
  level2_compact:
    enabled: false
  level3_compact:
    enabled: false
    model: level3
    context_usage_ratio: 0.25
    threshold_chars: 123
    thinking_enabled: true

models:
  memory:
    provider: test
    protocol: anthropic
    api_key: key
    base_url: http://example.invalid
    model_name: memory-model
  level3:
    provider: test
    protocol: anthropic
    api_key: key
    base_url: http://example.invalid
    model_name: level3-model
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(config_text, encoding="utf-8")
            created_clients = []

            class DummyModelClient:
                def __init__(self, model_key=None, config_path="config.yaml"):
                    self.model_key = model_key
                    self.config_path = config_path
                    self.model_config = {"protocol": "anthropic"}
                    created_clients.append(self)

            with patch("src.MemoryManagerAgent.ModelClient", DummyModelClient):
                manager = MemoryManagerAgent(
                    protocol="openai",
                    config_path=str(config_path),
                    memory_model_key="memory",
                    level3_system_prompt="test level3 system prompt",
                    level2_system_prompt="test level2 system prompt",
                )

        self.assertFalse(manager.level2_enabled)
        self.assertFalse(manager.level3_enabled)
        self.assertEqual(manager.level3_context_usage_ratio, 0.25)
        self.assertEqual(manager.level3_threshold_chars, 123)
        self.assertTrue(manager.level3_thinking_enabled)
        self.assertEqual([client.model_key for client in created_clients], ["memory", "level3"])
        self.assertEqual(created_clients[0].config_path, str(config_path))
        self.assertIs(manager.model_client, created_clients[0])
        self.assertIs(manager.level3_model_client, created_clients[1])

    def test_openai_level3_compacts_old_long_tool_results_only(self):
        response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "first long result",
                    "information": ["important detail"],
                },
                {
                    "tool_result_id": "tr_000002",
                    "summary": "short result should be ignored",
                    "information": ["ignored"],
                },
                {
                    "tool_result_id": "tr_999999",
                    "summary": "unknown",
                    "information": ["ignored"],
                },
            ]
        })
        manager = make_manager("openai", response)
        long_content = "x" * 700
        short_content = "s" * 500

        manager.append_user_message({"role": "user", "content": "do the task"})
        for index in range(1, 11):
            call_id = f"call_{index}"
            content = short_content if index == 2 else long_content
            manager.append_assistant_message(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call_id, "type": "function"}],
                },
                token_usage=self._usage(index * 1500),
            )
            manager.append_tool_result_messages(
                [{"role": "tool", "tool_call_id": call_id, "content": content}],
                [{"id": call_id, "name": "browser_snapshot", "input": {"index": index}}],
            )

        first_history = self._openai_tool_content(manager.history, "call_1")
        first_full = self._openai_tool_content(manager.full_history, "call_1")
        second_history = self._openai_tool_content(manager.history, "call_2")
        recent_history = self._openai_tool_content(manager.history, "call_10")

        self.assertIn("[LEVEL3_COMPACTED_TOOL_RESULT]", first_history)
        self.assertIn("first long result", first_history)
        self.assertEqual(first_full, long_content)
        self.assertEqual(second_history, short_content)
        self.assertEqual(recent_history, long_content)
        self.assertEqual(len(manager.model_client.calls), 1)
        self.assertEqual(manager.model_client.calls[0]["kwargs"]["max_tokens"], 4096)
        self.assertTrue(manager.model_client.calls[0]["kwargs"]["disable_thinking"])

    def test_anthropic_level3_replaces_matching_blocks_in_combined_message(self):
        response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "first block",
                    "information": ["detail one"],
                },
                {
                    "tool_result_id": "tr_000003",
                    "summary": "third block",
                    "information": ["detail three"],
                },
            ]
        })
        manager = make_manager("anthropic", response)
        long_content = "a" * 700

        manager.append_user_message({"role": "user", "content": "do the task"})
        manager.append_assistant_message(
            {"role": "assistant", "content": [{"type": "text", "text": "planning"}]},
            token_usage=self._usage(15000),
        )
        messages = []
        tool_calls = []
        for index in range(1, 11):
            call_id = f"call_{index}"
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": long_content,
                        "is_error": False,
                    }
                ],
            })
            tool_calls.append({
                "id": call_id,
                "name": "browser_snapshot",
                "input": {"index": index},
            })

        manager.append_tool_result_messages(messages, tool_calls)

        combined_history = manager.history[-1]["content"]
        combined_full = manager.full_history[-1]["content"]

        self.assertIn("[LEVEL3_COMPACTED_TOOL_RESULT]", combined_history[0]["content"])
        self.assertIn("first block", combined_history[0]["content"])
        self.assertIn("[LEVEL3_COMPACTED_TOOL_RESULT]", combined_history[2]["content"])
        self.assertIn("third block", combined_history[2]["content"])
        self.assertEqual(combined_history[9]["content"], long_content)
        self.assertEqual(combined_full[0]["content"], long_content)
        self.assertEqual(combined_history[0]["tool_use_id"], "call_1")
        self.assertFalse(combined_history[0]["is_error"])

    def test_level3_request_removes_thinking_and_avoids_candidate_content_duplication(self):
        response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "first block",
                    "information": ["detail one"],
                }
            ]
        })
        manager = make_manager("anthropic", response)

        manager.append_user_message({"role": "user", "content": "do the task"})
        manager.append_assistant_message(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "private-thinking-token",
                        "signature": "secret-signature-token",
                    },
                    {
                        "type": "text",
                        "text": "visible assistant note",
                    },
                ],
            },
            token_usage=self._usage(15000),
        )

        messages = []
        tool_calls = []
        for index in range(1, 11):
            call_id = f"call_{index}"
            content = f"unique_payload_{index:02d}_" + ("q" * 650)
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": content,
                        "is_error": False,
                    }
                ],
            })
            tool_calls.append({
                "id": call_id,
                "name": "browser_snapshot",
                "input": {"index": index},
            })

        manager.append_tool_result_messages(messages, tool_calls)

        request_text = manager.model_client.calls[0]["messages"][0]["content"]
        request_payload = json.loads(request_text)
        candidates = request_payload["tool_results_to_compact"]

        self.assertIn("secret-signature-token", json.dumps(manager.full_history, ensure_ascii=False))
        self.assertNotIn("secret-signature-token", request_text)
        self.assertNotIn("private-thinking-token", request_text)
        self.assertIn("visible assistant note", request_text)
        self.assertTrue(all("原始内容" not in candidate for candidate in candidates))
        self.assertTrue(all("preservation_level" not in candidate for candidate in candidates))
        self.assertTrue(all("level3_compact_strategy" not in candidate for candidate in candidates))
        self.assertEqual(request_text.count("unique_payload_01_"), 1)
        self.assertIn("tr_000001", request_text)
        self.assertIn('"information"', request_text)
        self.assertNotIn('"key_details"', request_text)
        requirements = request_payload["output_requirements"]
        self.assertIn("只输出严格 JSON。", requirements)
        self.assertIn(
            "只能为 tool_results_to_compact 中列出的 tool_result_id 生成 compaction；如果某个 tool_result_id 对应的 tool_result 被判断为 L1，则不可压缩，不能生成 compaction。",
            requirements,
        )
        self.assertTrue(all("Return strict JSON only." not in item for item in requirements))
        self.assertTrue(all("Only generate compactions" not in item for item in requirements))

    def test_level3_can_be_disabled(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", json.dumps({"compactions": []})),
            protocol="openai",
            level3_enabled=False,
            level3_threshold_chars=1,
            level3_recent_keep=0,
            level3_max_context_tokens=100,
            level3_context_usage_ratio=0.1,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_one_openai_tool_step(
            manager,
            call_id="call_1",
            content="long enough content",
            input_tokens=1000,
        )

        self.assertEqual(len(manager.model_client.calls), 0)

    def test_anthropic_cache_usage_counts_toward_current_input_context(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("anthropic", json.dumps({"compactions": []})),
            protocol="anthropic",
            level2_enabled=False,
            level3_enabled=False,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_assistant_message(
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            token_usage={
                "input_tokens": 319,
                "cache_creation_input_tokens": 21,
                "cache_read_input_tokens": 13980,
                "output_tokens": 10,
            },
        )

        self.assertEqual(manager._latest_context_input_tokens, 14320)

    def test_level3_trigger_uses_delta_from_post_compact_baseline(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("anthropic", json.dumps({"compactions": []})),
            protocol="anthropic",
            level2_enabled=False,
            level3_max_context_tokens=128000,
            level3_context_usage_ratio=0.1,
            level3_system_prompt="test level3 system prompt",
            verbose=True,
        )
        manager._last_level3_compact_input_tokens = 27885
        manager._level3_pending_post_compact_baseline = True
        manager._record_llm_token_usage({
            "input_tokens": 625,
            "output_tokens": 26,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 18432,
            "total_tokens": 651,
        })

        with patch("builtins.print") as mocked_print:
            self.assertFalse(manager._should_trigger_level3_compact())

        printed = "\n".join(str(call.args[0]) for call in mocked_print.call_args_list)
        self.assertEqual(manager._last_level3_compact_input_tokens, 19057)
        self.assertIn("level3 effective input token delta: 0", printed)
        self.assertNotIn("-8828", printed)

        manager._record_llm_token_usage({
            "input_tokens": 31856,
            "output_tokens": 10,
        })
        self.assertFalse(manager._should_trigger_level3_compact())

        manager._record_llm_token_usage({
            "input_tokens": 31857,
            "output_tokens": 10,
        })
        self.assertTrue(manager._should_trigger_level3_compact())

    def test_level3_thinking_enabled_controls_disable_thinking_param(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", json.dumps({"compactions": []})),
            protocol="openai",
            level3_thinking_enabled=True,
            level3_threshold_chars=1,
            level3_recent_keep=0,
            level3_max_context_tokens=100,
            level3_context_usage_ratio=0.1,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_one_openai_tool_step(
            manager,
            call_id="call_1",
            content="long enough content",
            input_tokens=1000,
        )

        self.assertFalse(manager.model_client.calls[0]["kwargs"]["disable_thinking"])

    def test_level3_can_use_independent_model_client(self):
        main_client = FakeModelClient("openai", json.dumps({"compactions": []}))
        level3_client = FakeModelClient("anthropic", json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "compacted by level3 client",
                    "information": ["detail"],
                }
            ]
        }))
        manager = MemoryManagerAgent(
            model_client=main_client,
            level3_model_client=level3_client,
            protocol="openai",
            level3_threshold_chars=1,
            level3_recent_keep=0,
            level3_max_context_tokens=100,
            level3_context_usage_ratio=0.1,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_one_openai_tool_step(
            manager,
            call_id="call_1",
            content="long enough content",
            input_tokens=1000,
        )

        first_history = self._openai_tool_content(manager.history, "call_1")
        self.assertEqual(len(main_client.calls), 0)
        self.assertEqual(len(level3_client.calls), 1)
        self.assertIn("compacted by level3 client", first_history)

    def test_level3_first_window_uses_full_context_and_later_window_omits_previous_window(self):
        responses = [
            json.dumps({
                "compactions": [
                    {
                        "tool_result_id": "tr_000001",
                        "summary": "first compacted",
                        "information": ["first detail"],
                    }
                ]
            }),
            json.dumps({
                "compactions": [
                    {
                        "tool_result_id": "tr_000002",
                        "summary": "second compacted",
                        "information": ["second detail"],
                    }
                ]
            }),
        ]
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", responses),
            protocol="openai",
            level2_max_context_tokens=1000000,
            level2_system_prompt="test level2 system prompt",
            level3_threshold_chars=1,
            level3_recent_keep=0,
            level3_max_context_tokens=100,
            level3_context_usage_ratio=0.5,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_one_openai_tool_step(
            manager,
            call_id="call_1",
            content="first_payload_long_enough",
            input_tokens=100,
        )
        self._append_one_openai_tool_step(
            manager,
            call_id="call_2",
            content="second_payload_long_enough",
            input_tokens=200,
        )
        self._append_one_openai_tool_step(
            manager,
            call_id="call_3",
            content="third_payload_long_enough",
            input_tokens=260,
        )

        self.assertEqual(len(manager.model_client.calls), 2)
        first_request = json.loads(manager.model_client.calls[0]["messages"][0]["content"])
        second_request = json.loads(manager.model_client.calls[1]["messages"][0]["content"])

        first_context = first_request["full_history_context"]
        self.assertEqual([item.get("完整历史索引") for item in first_context], [0, 1, 2])
        self.assertNotIn("omitted_context", json.dumps(first_context, ensure_ascii=False))
        self.assertIn("first_payload_long_enough", json.dumps(first_context, ensure_ascii=False))

        second_context = second_request["full_history_context"]
        self.assertEqual(second_context[0]["role"], "user")
        self.assertEqual(second_context[0]["完整历史索引"], 0)
        self.assertEqual(second_context[1]["type"], "omitted_context")
        self.assertEqual(second_context[1]["source_start_full_history_index"], 1)
        self.assertEqual(second_context[1]["source_end_full_history_index"], 2)
        self.assertEqual([item.get("完整历史索引") for item in second_context[2:]], [3, 4, 5, 6])
        second_context_text = json.dumps(second_context, ensure_ascii=False)
        self.assertNotIn("first_payload_long_enough", second_context_text)
        self.assertIn("second_payload_long_enough", second_context_text)
        self.assertIn("third_payload_long_enough", second_context_text)
        self.assertEqual(
            [item["tool_result_id"] for item in second_request["tool_results_to_compact"]],
            ["tr_000002", "tr_000003"],
        )

    def test_level3_loader_includes_preservation_levels_and_level3_strategies(self):
        prompt = MemoryManagerPromptLoader().load()

        self.assertIn("Tool Result Preservation Levels", prompt)
        self.assertIn('"L1"', prompt)
        self.assertIn('"level3_compact_strategy": "不可压缩，保持原样。"', prompt)
        self.assertNotIn("key_details", prompt)
        self.assertNotIn("# Metadata", prompt)
        self.assertNotIn("Only compact tool_result content longer than", prompt)
        self.assertNotIn("Level3 trigger is controlled", prompt)

    def test_invalid_compact_response_does_not_modify_history(self):
        manager = make_manager("openai", "not json")
        long_content = "z" * 700

        manager.append_user_message({"role": "user", "content": "do the task"})
        for index in range(1, 11):
            call_id = f"call_{index}"
            manager.append_assistant_message(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call_id, "type": "function"}],
                },
                token_usage=self._usage(index * 1500),
            )
            manager.append_tool_result_messages(
                [{"role": "tool", "tool_call_id": call_id, "content": long_content}],
                [{"id": call_id, "name": "browser_snapshot", "input": {"index": index}}],
            )

        self.assertNotIn("[LEVEL3_COMPACTED_TOOL_RESULT]", json.dumps(manager.history))
        self.assertEqual(self._openai_tool_content(manager.history, "call_1"), long_content)
        self.assertEqual(self._openai_tool_content(manager.full_history, "call_1"), long_content)

    def test_openai_history_can_use_anthropic_compact_model(self):
        response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "compacted by anthropic memory model",
                    "information": ["detail from independent compact model"],
                }
            ]
        })
        compact_client = FakeModelClient("anthropic", response)
        manager = MemoryManagerAgent(
            model_client=compact_client,
            protocol="openai",
            level3_system_prompt="test compact system prompt",
        )
        long_content = "m" * 700

        manager.append_user_message({"role": "user", "content": "do the task"})
        for index in range(1, 11):
            call_id = f"call_{index}"
            manager.append_assistant_message(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call_id, "type": "function"}],
                },
                token_usage=self._usage(index * 1500),
            )
            manager.append_tool_result_messages(
                [{"role": "tool", "tool_call_id": call_id, "content": long_content}],
                [{"id": call_id, "name": "browser_snapshot", "input": {"index": index}}],
            )

        first_history = self._openai_tool_content(manager.history, "call_1")

        self.assertIn("[LEVEL3_COMPACTED_TOOL_RESULT]", first_history)
        self.assertIn("compacted by anthropic memory model", first_history)
        self.assertEqual(compact_client.calls[0]["raw"], True)

    def test_level3_does_not_preclassify_candidates_or_block_model_compaction(self):
        response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "model decided this result can be compacted",
                    "information": ["model-selected information"],
                }
            ]
        })
        manager = make_manager("openai", response)
        original_content = "def important():\n    return 'must stay exact'\n" + ("c" * 700)

        manager.append_user_message({"role": "user", "content": "do the task"})
        for index in range(1, 11):
            call_id = f"call_{index}"
            manager.append_assistant_message(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call_id, "type": "function"}],
                },
                token_usage=self._usage(index * 1500),
            )
            manager.append_tool_result_messages(
                [{"role": "tool", "tool_call_id": call_id, "content": original_content}],
                [{"id": call_id, "name": "file_read", "input": {"index": index}}],
            )

        request_text = manager.model_client.calls[0]["messages"][0]["content"]
        request_payload = json.loads(request_text)
        first_candidate = request_payload["tool_results_to_compact"][0]
        first_history = self._openai_tool_content(manager.history, "call_1")

        self.assertNotIn("preservation_level", first_candidate)
        self.assertNotIn("level3_compact_strategy", first_candidate)
        self.assertIn("[LEVEL3_COMPACTED_TOOL_RESULT]", first_history)
        self.assertIn("model decided this result can be compacted", first_history)

    def test_level2_triggers_when_candidate_reaches_half_context(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", json.dumps({"checkpoints": []})),
            protocol="openai",
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_max_context_tokens=1000,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(manager, 2, input_tokens=400)
        self.assertEqual(len(manager.model_client.calls), 0)

        self._append_openai_tool_steps(manager, 2, start_index=3, input_tokens=600)
        self.assertEqual(len(manager.model_client.calls), 1)

    def test_level2_can_be_disabled(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", json.dumps({"checkpoints": []})),
            protocol="openai",
            level2_enabled=False,
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_max_context_tokens=1000,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(manager, 4, input_tokens=1000)

        self.assertEqual(len(manager.model_client.calls), 0)
        self.assertEqual(len(manager._level2_checkpoints), 0)

    def test_level2_keeps_recent_fifteen_tool_results_unchanged(self):
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", json.dumps({"checkpoints": []})),
            protocol="openai",
            level2_system_prompt="test level2 system prompt",
            level2_max_context_tokens=100,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(manager, 17, tool_content="z" * 1000, input_tokens=1000)
        self.assertEqual(len(manager.model_client.calls), 0)

        self._append_openai_tool_steps(manager, 1, start_index=18, tool_content="z" * 1000, input_tokens=1000)
        self.assertEqual(len(manager.model_client.calls), 1)
        request = json.loads(manager.model_client.calls[0]["messages"][0]["content"])
        self.assertEqual(request["candidate_span"]["source_end_full_history_index"], 6)

    def test_level2_checkpoint_replaces_middle_span_and_preserves_full_history(self):
        response = json.dumps({
            "checkpoints": [
                {
                    "description": "inspected the first three tool steps",
                    "outcome": "completed",
                    "success_path_and_experience": ["read snapshots before acting"],
                    "failures_and_lessons": ["first selector was stale"],
                    "key_lossless_information": ["exact path: src/example.py"],
                    "environment_state_changes": ["no files changed"],
                    "source_start_full_history_index": 1,
                    "source_end_full_history_index": 6,
                    "confidence": 0.91,
                }
            ]
        })
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", response),
            protocol="openai",
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_max_context_tokens=1000,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(manager, 2, input_tokens=400)
        self.assertEqual(len(manager.model_client.calls), 0)
        self._append_openai_tool_steps(manager, 2, start_index=3, input_tokens=600)
        manager.append_assistant_message(
            {"role": "assistant", "content": "final answer"},
            message_kind="natural_language",
        )

        history_text = json.dumps(manager.get_history(), ensure_ascii=False)

        self.assertIn("[LEVEL2_CHECKPOINT cp_000001]", history_text)
        self.assertIn("inspected the first three tool steps", history_text)
        self.assertNotIn('"call_1"', history_text)
        self.assertIn('"call_4"', history_text)
        self.assertIn("final answer", history_text)
        self.assertIn("call_1", json.dumps(manager.full_history, ensure_ascii=False))
        self.assertEqual(len(manager._level2_checkpoints), 1)
        self.assertEqual(manager._level2_checkpoints[0].source_start_full_history_index, 1)
        self.assertEqual(manager._level2_checkpoints[0].source_end_full_history_index, 6)

    def test_level2_checkpoint_can_represent_abandoned_direction(self):
        response = json.dumps({
            "checkpoints": [
                {
                    "description": "abandoned selector-based clicking and switched methods",
                    "outcome": "abandoned",
                    "success_path_and_experience": ["switched to direct ref from fresh snapshot"],
                    "failures_and_lessons": ["text selector lookup was unreliable"],
                    "key_lossless_information": ["failed selector: text=Submit"],
                    "environment_state_changes": ["no browser state changed before switching"],
                    "source_start_full_history_index": 1,
                    "source_end_full_history_index": 6,
                    "confidence": 0.92,
                }
            ]
        })
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", response),
            protocol="openai",
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_max_context_tokens=1000,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(manager, 3, input_tokens=600)

        history_text = json.dumps(manager.get_history(), ensure_ascii=False)

        self.assertEqual(manager._level2_checkpoints[0].outcome, "abandoned")
        self.assertIn("outcome:", history_text)
        self.assertIn("abandoned", history_text)
        self.assertIn("text selector lookup was unreliable", history_text)

    def test_level2_accepts_multiple_ordered_checkpoints_and_ignores_overlap(self):
        response = json.dumps({
            "checkpoints": [
                {
                    "description": "first checkpoint",
                    "outcome": "completed",
                    "success_path_and_experience": ["done first"],
                    "failures_and_lessons": [],
                    "key_lossless_information": ["first info"],
                    "environment_state_changes": [],
                    "source_start_full_history_index": 1,
                    "source_end_full_history_index": 6,
                    "confidence": 0.9,
                },
                {
                    "description": "overlapping checkpoint ignored",
                    "outcome": "partial",
                    "success_path_and_experience": ["overlap"],
                    "failures_and_lessons": [],
                    "key_lossless_information": [],
                    "environment_state_changes": [],
                    "source_start_full_history_index": 5,
                    "source_end_full_history_index": 10,
                    "confidence": 0.9,
                },
                {
                    "description": "second checkpoint",
                    "outcome": "completed",
                    "success_path_and_experience": ["done second"],
                    "failures_and_lessons": [],
                    "key_lossless_information": ["second info"],
                    "environment_state_changes": [],
                    "source_start_full_history_index": 7,
                    "source_end_full_history_index": 12,
                    "confidence": 0.9,
                },
            ]
        })
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", response),
            protocol="openai",
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_min_candidate_tool_results=6,
            level2_max_context_tokens=1000,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(manager, 6, input_tokens=600)

        history_text = json.dumps(manager.get_history(), ensure_ascii=False)

        self.assertEqual(len(manager._level2_checkpoints), 2)
        self.assertIn("first checkpoint", history_text)
        self.assertIn("second checkpoint", history_text)
        self.assertNotIn("overlapping checkpoint ignored", history_text)

    def test_level2_takes_precedence_over_level3_inside_checkpoint_span(self):
        level3_response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "inside checkpoint should be hidden",
                    "information": ["inside detail"],
                },
                {
                    "tool_result_id": "tr_000020",
                    "summary": "outside checkpoint stays visible",
                    "information": ["outside detail"],
                },
            ]
        })
        level2_response = json.dumps({
            "checkpoints": [
                {
                    "description": "checkpoint covers the first three steps",
                    "outcome": "completed",
                    "success_path_and_experience": ["covered"],
                    "failures_and_lessons": [],
                    "key_lossless_information": ["checkpoint info"],
                    "environment_state_changes": [],
                    "source_start_full_history_index": 1,
                    "source_end_full_history_index": 6,
                    "confidence": 0.9,
                }
            ]
        })
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("openai", [level3_response, level2_response]),
            protocol="openai",
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_min_candidate_tool_results=30,
            level2_max_context_tokens=1000,
            level2_context_usage_ratio=0.5,
            level3_trigger_interval=30,
            level3_max_context_tokens=1000,
            level3_recent_keep=0,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_openai_tool_steps(
            manager,
            30,
            tool_content="x" * 700,
            tool_name="browser_snapshot",
            input_tokens=lambda index: 50 if index < 30 else 600,
        )

        history_text = json.dumps(manager.get_history(), ensure_ascii=False)

        self.assertIn("[LEVEL2_CHECKPOINT cp_000001]", history_text)
        self.assertIn("checkpoint covers the first three steps", history_text)
        self.assertNotIn("inside checkpoint should be hidden", history_text)
        self.assertIn("outside checkpoint stays visible", history_text)
        self.assertIn("x" * 700, json.dumps(manager.full_history, ensure_ascii=False))

    def test_level2_rejects_anthropic_span_that_cuts_tool_pair(self):
        response = json.dumps({
            "checkpoints": [
                {
                    "description": "invalid cut",
                    "outcome": "failed",
                    "success_path_and_experience": ["bad"],
                    "failures_and_lessons": [],
                    "key_lossless_information": [],
                    "environment_state_changes": [],
                    "source_start_full_history_index": 2,
                    "source_end_full_history_index": 2,
                    "confidence": 0.9,
                }
            ]
        })
        manager = MemoryManagerAgent(
            model_client=FakeModelClient("anthropic", response),
            protocol="anthropic",
            level2_system_prompt="test level2 system prompt",
            level2_recent_keep_tool_results=0,
            level2_max_context_tokens=1,
            level3_trigger_interval=999,
            level3_system_prompt="test level3 system prompt",
        )

        manager.append_user_message({"role": "user", "content": "do the task"})
        self._append_anthropic_tool_steps(manager, 3, input_tokens=1000)

        self.assertEqual(len(manager._level2_checkpoints), 0)
        self.assertNotIn("[LEVEL2_CHECKPOINT", json.dumps(manager.get_history(), ensure_ascii=False))

    @staticmethod
    def _openai_tool_content(messages, tool_call_id):
        for message in messages:
            if message.get("role") == "tool" and message.get("tool_call_id") == tool_call_id:
                return message.get("content")
        raise AssertionError(f"tool result not found: {tool_call_id}")

    @staticmethod
    def _usage(input_tokens):
        return {
            "input_tokens": input_tokens,
            "output_tokens": 10,
            "total_tokens": input_tokens + 10,
        }

    @staticmethod
    def _append_openai_tool_steps(
        manager,
        count,
        start_index=1,
        tool_content=None,
        input_tokens=None,
        tool_name="file_read",
    ):
        for index in range(start_index, start_index + count):
            call_id = f"call_{index}"
            usage_tokens = (
                input_tokens(index)
                if callable(input_tokens)
                else input_tokens
            )
            manager.append_assistant_message(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": "{}",
                            },
                        }
                    ],
                },
                token_usage=MemoryManagerAgentTest._usage(usage_tokens) if usage_tokens else None,
            )
            manager.append_tool_result_messages(
                [{
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_content if tool_content is not None else f"tool result {index}",
                }],
                [{
                    "id": call_id,
                    "name": tool_name,
                    "input": {"index": index},
                }],
            )

    @staticmethod
    def _append_one_openai_tool_step(
        manager,
        call_id,
        content,
        input_tokens,
        tool_name="browser_snapshot",
    ):
        manager.append_assistant_message(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": "{}",
                        },
                    }
                ],
            },
            token_usage=MemoryManagerAgentTest._usage(input_tokens),
        )
        manager.append_tool_result_messages(
            [{
                "role": "tool",
                "tool_call_id": call_id,
                "content": content,
            }],
            [{
                "id": call_id,
                "name": tool_name,
                "input": {"call_id": call_id},
            }],
        )

    @staticmethod
    def _append_anthropic_tool_steps(
        manager,
        count,
        start_index=1,
        input_tokens=None,
    ):
        for index in range(start_index, start_index + count):
            call_id = f"call_{index}"
            usage_tokens = (
                input_tokens(index)
                if callable(input_tokens)
                else input_tokens
            )
            manager.append_assistant_message(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": "file_read",
                            "input": {"index": index},
                        }
                    ],
                },
                token_usage=MemoryManagerAgentTest._usage(usage_tokens) if usage_tokens else None,
            )
            manager.append_tool_result_messages(
                [{
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": f"tool result {index}",
                            "is_error": False,
                        }
                    ],
                }],
                [{
                    "id": call_id,
                    "name": "file_read",
                    "input": {"index": index},
                }],
            )


if __name__ == "__main__":
    unittest.main()
