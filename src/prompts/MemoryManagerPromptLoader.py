from datetime import datetime

from src.prompts.PromptLoader import PromptLoader


class MemoryManagerPromptLoader(PromptLoader):
    def __init__(
        self,
        root_dir=None,
        role_path="memory/meta/memory_manage/level3_role.md",
        constitution_path="memory/meta/memory_manage/level3_constitution.md",
        level_name="三级",
        threshold_chars=500,
        recent_keep_tool_results=5,
        window_tool_results=15,
    ):
        super().__init__(root_dir=root_dir)
        self.role_path = role_path
        self.constitution_path = constitution_path
        self.level_name = level_name
        self.threshold_chars = threshold_chars
        self.recent_keep_tool_results = recent_keep_tool_results
        self.window_tool_results = window_tool_results

    def load(self):
        role = self.read_text(self.role_path)
        constitution = self.read_text(self.constitution_path)
        current_date = datetime.now().strftime("%Y-%m-%d")

        return "\n\n".join([
            self._section("角色", role),
            self._section("宪法", constitution),
            self._section(
                "元信息",
                "\n".join([
                    f"- 当前日期：{current_date}",
                    f"- 压缩层级：{self.level_name}",
                    f"- 仅压缩内容长度超过 {self.threshold_chars} 个字符的 tool_result。",
                    f"- 最近 {self.recent_keep_tool_results} 个 tool_result 必须保持不变。",
                    f"- 使用最近 {self.window_tool_results} 个 tool_result 覆盖的完整历史作为三级压缩上下文窗口。",
                ]),
            ),
        ])

    @staticmethod
    def _section(title, content):
        return f"# {title}\n{content}"
