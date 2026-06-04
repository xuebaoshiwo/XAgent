import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.XAgent import XAgent


class DummyModelClient:
    instances = []

    def __init__(self, model_key=None, config_path="config.yaml"):
        self.model_key = model_key
        self.config_path = config_path
        self.model_config = {"protocol": "anthropic"}
        self.__class__.instances.append(self)


class DummyPromptLoader:
    def __init__(self, *args, **kwargs):
        pass

    def load(self):
        return "system prompt"


class DummyToolManager:
    def __init__(self, protocol):
        self.protocol = protocol


class DummyMessageHandler:
    def __init__(self, protocol):
        self.protocol = protocol


class DummyBrowserBridge:
    def start(self):
        pass

    def stop(self):
        pass


class XAgentConfigTest(unittest.TestCase):
    def test_working_memory_config_is_owned_by_memory_manager(self):
        config_text = """
default_model: main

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
  main:
    provider: test
    protocol: anthropic
    api_key: key
    base_url: http://example.invalid
    model_name: main-model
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
            captured = {}
            DummyModelClient.instances = []

            def fake_memory_manager(**kwargs):
                captured.update(kwargs)
                return type("DummyMemoryManager", (), {
                    "history": [],
                    "full_history": [],
                    "append_user_message": lambda self, message: None,
                    "get_history": lambda self: [],
                    "append_assistant_message": lambda self, *args, **kwargs: None,
                    "append_tool_result_messages": lambda self, *args, **kwargs: None,
                })()

            with patch("src.XAgent.ModelClient", DummyModelClient), \
                 patch("src.XAgent.SystemPromptLoader", DummyPromptLoader), \
                 patch("src.XAgent.ToolManager", DummyToolManager), \
                 patch("src.XAgent.UserMessageHandeler", DummyMessageHandler), \
                 patch("src.XAgent.LlmMessageHandeler", DummyMessageHandler), \
                 patch("src.XAgent.MemoryManagerAgent", side_effect=fake_memory_manager), \
                 patch("src.XAgent.get_browser_bridge", return_value=DummyBrowserBridge()):
                agent = XAgent(memory_model_key="memory", config_path=str(config_path))

            self.assertIsNotNone(agent)
            self.assertEqual([client.model_key for client in DummyModelClient.instances], [
                None,
            ])
            self.assertEqual(captured["config_path"], str(config_path))
            self.assertEqual(captured["memory_model_key"], "memory")
            self.assertNotIn("model_client", captured)
            self.assertNotIn("compact_protocol", captured)
            self.assertNotIn("level2_enabled", captured)
            self.assertNotIn("level3_enabled", captured)
            self.assertNotIn("level3_model_client", captured)


if __name__ == "__main__":
    unittest.main()
