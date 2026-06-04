import unittest

from src.message.MessageHandeler import LlmMessageHandeler


class LlmMessageHandelerTest(unittest.TestCase):
    def test_anthropic_stream_preserves_thinking_blocks_with_tool_use(self):
        stream = [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "thinking",
                    "thinking": "",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": "reasoning",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "signature_delta",
                    "signature": "sig",
                },
            },
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "text",
                    "text": "",
                },
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "text_delta",
                    "text": "I will run a tool.",
                },
            },
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "code_run",
                    "input": {},
                },
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"type":"python"}',
                },
            },
        ]

        handled = LlmMessageHandeler("anthropic").handle(iter(stream))

        self.assertEqual(handled.kind, "tool_calls")
        self.assertEqual(handled.assistant_message["content"][0], {
            "type": "thinking",
            "thinking": "reasoning",
            "signature": "sig",
        })
        self.assertEqual(handled.assistant_message["content"][1]["text"], "I will run a tool.")
        self.assertEqual(handled.tool_calls[0]["name"], "code_run")
        self.assertEqual(handled.tool_calls[0]["input"], {"type": "python"})

    def test_openai_stream_preserves_reasoning_content(self):
        stream = [
            {
                "choices": [
                    {
                        "delta": {
                            "reasoning_content": "think ",
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "content": "answer",
                        }
                    }
                ]
            },
        ]

        handled = LlmMessageHandeler("openai").handle(iter(stream))

        self.assertEqual(handled.kind, "natural_language")
        self.assertEqual(handled.content, "answer")
        self.assertEqual(handled.assistant_message["content"], "answer")
        self.assertEqual(handled.assistant_message["reasoning_content"], "think ")

    def test_openai_stream_usage_is_normalized(self):
        handled = LlmMessageHandeler("openai").handle(iter([
            {"choices": [{"delta": {"content": "hello"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 123,
                    "completion_tokens": 7,
                    "total_tokens": 130,
                },
            },
        ]))

        self.assertEqual(handled.content, "hello")
        self.assertEqual(handled.token_usage["input_tokens"], 123)
        self.assertEqual(handled.token_usage["output_tokens"], 7)
        self.assertEqual(handled.token_usage["total_tokens"], 130)

    def test_anthropic_stream_usage_is_normalized(self):
        handled = LlmMessageHandeler("anthropic").handle(iter([
            {
                "type": "message_start",
                "message": {
                    "usage": {
                        "input_tokens": 200,
                        "output_tokens": 1,
                    }
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "text",
                    "text": "",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "text_delta",
                    "text": "hello",
                },
            },
            {
                "type": "message_delta",
                "delta": {
                    "usage": {
                        "output_tokens": 9,
                    }
                },
            },
        ]))

        self.assertEqual(handled.content, "hello")
        self.assertEqual(handled.token_usage["input_tokens"], 200)
        self.assertEqual(handled.token_usage["output_tokens"], 9)
        self.assertEqual(handled.token_usage["total_tokens"], 209)


if __name__ == "__main__":
    unittest.main()
