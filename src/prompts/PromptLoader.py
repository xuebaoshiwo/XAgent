from datetime import datetime
from pathlib import Path


class PromptLoader:
    def __init__(self, root_dir=None):
        self.root_dir = self._resolve_root_dir(root_dir)

    def load(self):
        raise NotImplementedError("PromptLoader load method not implemented")

    def read_text(self, path):
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = self.root_dir / file_path

        if not file_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Prompt path is not a file: {file_path}")

        return file_path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _resolve_root_dir(root_dir):
        if root_dir is None:
            return Path.cwd()

        root_path = Path(root_dir)
        if not root_path.is_absolute():
            root_path = Path.cwd() / root_path

        return root_path


class SystemPromptLoader(PromptLoader):
    def __init__(
        self,
        root_dir=None,
        role_path="memory/meta/role.md",
        constitution_path="memory/meta/constitution.md",
        code_run_root_dir=None,
    ):
        super().__init__(root_dir=root_dir)
        self.role_path = role_path
        self.constitution_path = constitution_path
        self.code_run_root_dir = self._resolve_code_run_root_dir(code_run_root_dir)

    def load(self):
        role = self.read_text(self.role_path)
        constitution = self.read_text(self.constitution_path)
        current_date = datetime.now().strftime("%Y-%m-%d")

        return "\n\n".join([
            self._section("Role", role),
            self._section("Constitution", constitution),
            self._section(
                "Meta",
                "\n".join([
                    f"- Current date: {current_date}",
                    f"- Default code_run root_dir: {self.code_run_root_dir}",
                ]),
            ),
        ])

    def _resolve_code_run_root_dir(self, code_run_root_dir):
        if code_run_root_dir is None:
            return str(self.root_dir)

        root_path = Path(code_run_root_dir)
        if not root_path.is_absolute():
            root_path = self.root_dir / root_path

        return str(root_path)

    @staticmethod
    def _section(title, content):
        return f"# {title}\n{content}"
