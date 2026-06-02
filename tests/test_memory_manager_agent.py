import json
import unittest

from src.MemoryManagerAgent import MemoryManagerAgent


class FakeModelClient:
    def __init__(self, protocol, response_text):
        self.protocol = protocol
        self.model_config = {"protocol": protocol}
        self.response_text = response_text
        self.calls = []

    def stream_response(self, messages, system=None, raw=False, **kwargs):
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
                            "content": self.response_text,
                        }
                    }
                ]
            }
            return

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
                "text": self.response_text,
            },
        }


def make_manager(protocol, response_text):
    return MemoryManagerAgent(
        model_client=FakeModelClient(protocol, response_text),
        protocol=protocol,
        level3_system_prompt="test compact system prompt",
    )


class MemoryManagerAgentTest(unittest.TestCase):
    def test_openai_level3_compacts_old_long_tool_results_only(self):
        response = json.dumps({
            "compactions": [
                {
                    "tool_result_id": "tr_000001",
                    "summary": "first long result",
                    "key_details": ["important detail"],
                },
                {
                    "tool_result_id": "tr_000002",
                    "summary": "short result should be ignored",
                    "key_details": ["ignored"],
                },
                {
                    "tool_result_id": "tr_999999",
                    "summary": "unknown",
                    "key_details": ["ignored"],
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
            manager.append_assistant_message({
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": call_id, "type": "function"}],
            })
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
                    "key_details": ["detail one"],
                },
                {
                    "tool_result_id": "tr_000003",
                    "summary": "third block",
                    "key_details": ["detail three"],
                },
            ]
        })
        manager = make_manager("anthropic", response)
        long_content = "a" * 700

        manager.append_user_message({"role": "user", "content": "do the task"})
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
                    "key_details": ["detail one"],
                }
            ]
        })
        manager = make_manager("anthropic", response)

        manager.append_user_message({"role": "user", "content": "do the task"})
        manager.append_assistant_message({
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
        })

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
        candidates = request_payload["待压缩工具结果"]

        self.assertIn("secret-signature-token", json.dumps(manager.full_history, ensure_ascii=False))
        self.assertNotIn("secret-signature-token", request_text)
        self.assertNotIn("private-thinking-token", request_text)
        self.assertIn("visible assistant note", request_text)
        self.assertTrue(all("原始内容" not in candidate for candidate in candidates))
        self.assertEqual(request_text.count("unique_payload_01_"), 1)
        self.assertIn("tr_000001", request_text)

    def test_invalid_compact_response_does_not_modify_history(self):
        manager = make_manager("openai", "not json")
        long_content = "z" * 700

        manager.append_user_message({"role": "user", "content": "do the task"})
        for index in range(1, 11):
            call_id = f"call_{index}"
            manager.append_tool_result_messages(
                [{"role": "tool", "tool_call_id": call_id, "content": long_content}],
                [{"id": call_id, "name": "file_read", "input": {"index": index}}],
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
                    "key_details": ["detail from independent compact model"],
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
            manager.append_tool_result_messages(
                [{"role": "tool", "tool_call_id": call_id, "content": long_content}],
                [{"id": call_id, "name": "file_read", "input": {"index": index}}],
            )

        first_history = self._openai_tool_content(manager.history, "call_1")

        self.assertIn("[LEVEL3_COMPACTED_TOOL_RESULT]", first_history)
        self.assertIn("compacted by anthropic memory model", first_history)
        self.assertEqual(compact_client.calls[0]["raw"], True)

    @staticmethod
    def _openai_tool_content(messages, tool_call_id):
        for message in messages:
            if message.get("role") == "tool" and message.get("tool_call_id") == tool_call_id:
                return message.get("content")
        raise AssertionError(f"tool result not found: {tool_call_id}")


if __name__ == "__main__":
    unittest.main()
