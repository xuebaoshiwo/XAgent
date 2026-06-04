import unittest
from unittest.mock import patch

from src.tools.browser_tools.BrowserTools import BrowserSnapshot


class BrowserSnapshotTest(unittest.TestCase):
    def test_schema_exposes_only_simple_snapshot_options(self):
        tool = BrowserSnapshot()

        self.assertEqual(
            set(tool.input_schema["properties"].keys()),
            {"tab_id", "view", "max_item", "max_text_char", "detail"},
        )
        self.assertEqual(tool.input_schema["properties"]["detail"]["default"], "compact")
        self.assertEqual(tool.input_schema["properties"]["detail"]["enum"], ["compact", "all"])
        self.assertIn("Prefer compact", tool.description)
        self.assertIn(
            "If the target element is missing, increase this value",
            tool.input_schema["properties"]["max_item"]["description"],
        )
        self.assertIn(
            "If important text is truncated",
            tool.input_schema["properties"]["max_text_char"]["description"],
        )
        self.assertNotIn("element_strategy", tool.input_schema["properties"])
        self.assertNotIn("include_rect", tool.input_schema["properties"])
        self.assertNotIn("include_selector", tool.input_schema["properties"])

    def test_run_uses_fixed_default_snapshot_strategy(self):
        raw_snapshot = {
            "url": "https://example.test",
            "title": "Example",
            "text": "abcdef",
            "elements": [
                {
                    "ref": "e1",
                    "role": "button",
                    "text": "x" * 200,
                    "selector": "#primary",
                    "rect": {"width": 10, "height": 10},
                },
                {
                    "ref": "e2",
                    "role": "link",
                    "text": "second",
                },
            ],
            "frames": [],
        }

        with patch(
            "src.tools.browser_tools.BrowserTools._command",
            return_value=raw_snapshot,
        ) as command:
            result = BrowserSnapshot().run(
                tab_id=123,
                view="both",
                max_item=1,
                max_text_char=4,
                detail="compact",
            )

        command.assert_called_once_with(
            "snapshot",
            {
                "element_strategy": "interactive",
                "raw_text_chars": 30000,
                "raw_element_limit": 2500,
                "max_scan_elements": 10000,
            },
            tab_id=123,
            timeout=15,
        )
        self.assertEqual(result["text"], "abcd...[truncated]")
        self.assertEqual(len(result["elements"]), 1)
        self.assertEqual(result["elements"][0]["text"], "x" * 120 + "...[truncated]")
        self.assertNotIn("selector", result["elements"][0])
        self.assertNotIn("rect", result["elements"][0])

    def test_all_detail_returns_raw_text_and_elements_without_tool_layer_limits(self):
        raw_snapshot = {
            "url": "https://example.test",
            "title": "Example",
            "text": "abcdef",
            "elements": [
                {
                    "ref": "e1",
                    "role": "generic",
                    "text": "first raw element",
                    "selector": "#first",
                    "rect": {"width": 20, "height": 20},
                },
                {
                    "ref": "e2",
                    "role": "button",
                    "text": "x" * 200,
                    "selector": "#second",
                    "rect": {"width": 10, "height": 10},
                },
            ],
            "frames": [],
        }

        with patch(
            "src.tools.browser_tools.BrowserTools._command",
            return_value=raw_snapshot,
        ) as command:
            result = BrowserSnapshot().run(
                view="both",
                max_item=1,
                max_text_char=4,
                detail="all",
            )

        command.assert_called_once_with(
            "snapshot",
            {
                "element_strategy": "all",
                "raw_text_chars": 1000000,
                "raw_element_limit": 100000,
                "max_scan_elements": 100000,
            },
            tab_id=None,
            timeout=15,
        )
        self.assertEqual(result["text"], "abcdef")
        self.assertFalse(result["text_truncated"])
        self.assertEqual(result["elements"], raw_snapshot["elements"])
        self.assertFalse(result["elements_truncated"])


if __name__ == "__main__":
    unittest.main()
