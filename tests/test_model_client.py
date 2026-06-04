import unittest

from src.model.ModelClient import ModelClient


class ModelClientThinkingConfigTest(unittest.TestCase):
    def test_anthropic_thinking_config_becomes_top_level_request_param(self):
        client = ModelClient.__new__(ModelClient)
        client.model_config = {
            "protocol": "anthropic",
            "thinking": {
                "enabled": True,
                "budget_tokens": 16000,
            },
        }

        params = client._merge_default_request_params({})

        self.assertEqual(params["thinking"], {
            "type": "enabled",
            "budget_tokens": 16000,
        })

    def test_openai_thinking_config_goes_through_extra_body(self):
        client = ModelClient.__new__(ModelClient)
        client.model_config = {
            "protocol": "openai",
            "thinking": {
                "enabled": True,
                "budget_tokens": 16000,
                "openai_field": "thinking",
            },
        }

        params = client._merge_default_request_params({})

        self.assertEqual(params["extra_body"], {
            "thinking": {
                "type": "enabled",
                "budget_tokens": 16000,
            }
        })

    def test_explicit_kwargs_override_config_defaults(self):
        client = ModelClient.__new__(ModelClient)
        client.model_config = {
            "protocol": "anthropic",
            "thinking": {
                "enabled": True,
                "budget_tokens": 16000,
            },
        }

        params = client._merge_default_request_params({
            "thinking": {
                "type": "enabled",
                "budget_tokens": 8000,
            }
        })

        self.assertEqual(params["thinking"]["budget_tokens"], 8000)

    def test_extra_body_defaults_are_merged(self):
        client = ModelClient.__new__(ModelClient)
        client.model_config = {
            "protocol": "openai",
            "request_params": {
                "extra_body": {
                    "custom": True,
                }
            },
            "thinking": {
                "enabled": True,
                "budget_tokens": 16000,
            },
        }

        params = client._merge_default_request_params({})

        self.assertEqual(params["extra_body"], {
            "custom": True,
            "thinking": {
                "type": "enabled",
                "budget_tokens": 16000,
            },
        })

    def test_openai_stream_usage_option_is_enabled_by_default(self):
        params = ModelClient._with_openai_stream_usage({})

        self.assertEqual(params["stream_options"], {"include_usage": True})

    def test_openai_stream_usage_option_preserves_existing_options(self):
        params = ModelClient._with_openai_stream_usage({
            "stream_options": {
                "include_usage": False,
                "custom": "value",
            }
        })

        self.assertEqual(params["stream_options"], {
            "include_usage": False,
            "custom": "value",
        })


if __name__ == "__main__":
    unittest.main()
