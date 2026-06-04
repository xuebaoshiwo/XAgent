import json
from datetime import datetime

from src.prompts.PromptLoader import PromptLoader


class MemoryManagerPromptLoader(PromptLoader):
    def __init__(
        self,
        root_dir=None,
        role_path="memory/meta/memory_manage/level3_role.md",
        constitution_path="memory/meta/memory_manage/level3_constitution.md",
        level_name="level3",
        preservation_levels_path="memory/meta/memory_manage/tool_result_preservation_levels.json",
        threshold_chars=500,
        recent_keep_tool_results=5,
        window_tool_results=15,
    ):
        super().__init__(root_dir=root_dir)
        self.role_path = role_path
        self.constitution_path = constitution_path
        self.preservation_levels_path = preservation_levels_path
        self.level_name = level_name
        self.threshold_chars = threshold_chars
        self.recent_keep_tool_results = recent_keep_tool_results
        self.window_tool_results = window_tool_results

    def load(self):
        role = self.read_text(self.role_path)
        constitution = self.read_text(self.constitution_path)

        return "\n\n".join([
            self._section("Role", role),
            self._section("Constitution", constitution),
            self._section(
                "Tool Result Preservation Levels",
                self._load_level3_preservation_levels(),
            ),
        ])

    @staticmethod
    def _section(title, content):
        return f"# {title}\n{content}"

    def _load_level3_preservation_levels(self):
        raw = self.read_text(self.preservation_levels_path)
        data = json.loads(raw)
        levels = data.get("levels", {})
        level3_levels = {}
        for level_name, level_config in levels.items():
            if not isinstance(level_config, dict):
                continue
            level3_levels[level_name] = {
                "definition": level_config.get("definition", ""),
                "level3_compact_strategy": level_config.get("level3_compact_strategy", ""),
            }
        return json.dumps({"levels": level3_levels}, ensure_ascii=False, indent=2)


class Level2MemoryManagerPromptLoader(PromptLoader):
    def __init__(
        self,
        root_dir=None,
        role_path="memory/meta/memory_manage/level2_role.md",
        constitution_path="memory/meta/memory_manage/level2_constitution.md",
        recent_keep_tool_results=15,
        min_candidate_tool_results=3,
        context_usage_ratio=0.5,
        max_context_tokens=128000,
        min_confidence=0.75,
    ):
        super().__init__(root_dir=root_dir)
        self.role_path = role_path
        self.constitution_path = constitution_path
        self.recent_keep_tool_results = recent_keep_tool_results
        self.min_candidate_tool_results = min_candidate_tool_results
        self.context_usage_ratio = context_usage_ratio
        self.max_context_tokens = max_context_tokens
        self.min_confidence = min_confidence

    def load(self):
        role = self.read_text(self.role_path)
        constitution = self.read_text(self.constitution_path)
        current_date = datetime.now().strftime("%Y-%m-%d")

        return "\n\n".join([
            self._section("Role", role),
            self._section("Constitution", constitution),
            self._section(
                "Metadata",
                "\n".join([
                    f"- Current date: {current_date}",
                    "- Compact level: level2 checkpoint compact.",
                    f"- Level2 trigger: compact only when effective main-model API input tokens have increased by {self.context_usage_ratio:.0%} of max context since the previous level2 compact.",
                    f"- Max context used for trigger: {self.max_context_tokens} tokens; do not use local token estimation.",
                    f"- Keep the tail context containing the most recent {self.recent_keep_tool_results} tool_results unchanged.",
                    f"- Candidate span should contain at least {self.min_candidate_tool_results} stable tool_results.",
                    f"- Only accept checkpoints with confidence >= {self.min_confidence}.",
                ]),
            ),
        ])

    @staticmethod
    def _section(title, content):
        return f"# {title}\n{content}"
