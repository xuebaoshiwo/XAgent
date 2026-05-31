from src.tools.Tool import Tool
from pathlib import Path
import os
import shutil
import subprocess
import sys


# read_file
class FileRead(Tool):
    def __init__(self):
        super().__init__()
        self.name = "file_read"
        self.description = "Read text from a local file, optionally limited by start line and line count."
        self.input_schema = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path to read. Relative paths are resolved from the current workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based line number to start reading from.",
                    "minimum": 1,
                    "default": 1,
                },
                "line_count": {
                    "type": "integer",
                    "description": "Maximum number of lines to read. Omit to read to the end.",
                    "minimum": 1,
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return.",
                    "minimum": 1,
                    "default": 20000,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        }

    def run(self, path, start_line=1, line_count=None, max_chars=20000):
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = Path.cwd() / file_path

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")

        start_line = int(start_line or 1)
        if start_line < 1:
            raise ValueError("start_line must be greater than or equal to 1.")

        if line_count is not None:
            line_count = int(line_count)
            if line_count < 1:
                raise ValueError("line_count must be greater than or equal to 1.")

        max_chars = int(max_chars or 20000)
        if max_chars < 1:
            raise ValueError("max_chars must be greater than or equal to 1.")

        text = file_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        start_index = start_line - 1
        end_index = None if line_count is None else start_index + line_count
        selected_lines = lines[start_index:end_index]
        content = "\n".join(selected_lines)
        truncated = len(content) > max_chars
        if truncated:
            content = content[:max_chars]

        return {
            "path": str(file_path),
            "start_line": start_line,
            "end_line": start_line + len(selected_lines) - 1 if selected_lines else start_line - 1,
            "truncated": truncated,
            "content": content,
        }


class FileWrite(Tool):
    def __init__(self):
        super().__init__()
        self.name = "file_write"
        self.description = "Write text to a local file. Creates the file if missing and [Dangerous] overwrites it if it exists."
        self.input_schema = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path to write. Relative paths are resolved from the current workspace.",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write to the file.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        }

    def run(self, path, content):
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = Path.cwd() / file_path

        if file_path.exists() and not file_path.is_file():
            raise ValueError(f"Path exists and is not a file: {file_path}")

        existed = file_path.exists()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

        return {
            "path": str(file_path),
            "existed": existed,
            "bytes_written": len(content.encode("utf-8")),
        }


class FilePatch(Tool):
    def __init__(self):
        super().__init__()
        self.name = "file_patch"
        self.description = "Patch an existing text file using exact string replacements; ambiguous matches fail unless replace_all is true."
        self.input_schema = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path to patch. Relative paths are resolved from the current workspace.",
                },
                "edits": {
                    "type": "array",
                    "description": "Exact replacements to apply in order.",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_string": {
                                "type": "string",
                                "description": "Exact text to find.",
                            },
                            "new_string": {
                                "type": "string",
                                "description": "Replacement text.",
                            },
                            "replace_all": {
                                "type": "boolean",
                                "description": "Replace all matches instead of requiring exactly one.",
                                "default": False,
                            },
                        },
                        "required": ["old_string", "new_string"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["path", "edits"],
            "additionalProperties": False,
        }

    def run(self, path, edits):
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = Path.cwd() / file_path

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")
        if not isinstance(edits, list) or not edits:
            raise ValueError("edits must be a non-empty list.")

        original_text = file_path.read_text(encoding="utf-8")
        patched_text = original_text
        applied_edits = []

        for index, edit in enumerate(edits):
            if not isinstance(edit, dict):
                raise ValueError(f"edit #{index} must be an object.")

            old_string = edit.get("old_string")
            new_string = edit.get("new_string")
            replace_all = bool(edit.get("replace_all", False))

            if old_string is None or new_string is None:
                raise ValueError(f"edit #{index} must include old_string and new_string.")
            if old_string == "":
                raise ValueError(f"edit #{index} old_string must not be empty.")

            match_count = patched_text.count(old_string)
            if match_count == 0:
                raise ValueError(f"edit #{index} old_string was not found.")
            if match_count > 1 and not replace_all:
                raise ValueError(
                    f"edit #{index} old_string matched {match_count} times; "
                    "provide more context or set replace_all to true."
                )

            limit = -1 if replace_all else 1
            patched_text = patched_text.replace(old_string, new_string, limit)
            applied_edits.append({
                "index": index,
                "replacements": match_count if replace_all else 1,
            })

        if patched_text != original_text:
            file_path.write_text(patched_text, encoding="utf-8")

        return {
            "path": str(file_path),
            "changed": patched_text != original_text,
            "edits_applied": len(applied_edits),
            "replacements": sum(edit["replacements"] for edit in applied_edits),
            "details": applied_edits,
        }


class AskUser(Tool):
    def __init__(self):
        super().__init__()
        self.name = "ask_user"
        self.description = "Ask the user for approval, missing information, or a choice before proceeding."
        self.input_schema = {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Why user input is needed.",
                    "enum": ["dangerous_action", "missing_information", "implementation_choice"],
                },
                "question": {
                    "type": "string",
                    "description": "Clear question to ask the user.",
                },
                "options": {
                    "type": "array",
                    "description": "Optional choices for the user.",
                    "items": {
                        "type": "string",
                    },
                },
                "recommended_option": {
                    "type": "string",
                    "description": "Optional recommended choice and should match one option when options are provided.",
                },
                "context": {
                    "type": "string",
                    "description": "Brief context the user needs to answer.",
                },
            },
            "required": ["reason", "question"],
            "additionalProperties": False,
        }

    def run(self, reason, question, options=None, recommended_option=None, context=None):
        if options is None:
            options = []
        if not isinstance(options, list):
            raise ValueError("options must be a list of strings.")
        if any(not isinstance(option, str) for option in options):
            raise ValueError("options must be a list of strings.")
        if recommended_option and options and recommended_option not in options:
            raise ValueError("recommended_option must match one of the provided options.")

        valid_reasons = {"dangerous_action", "missing_information", "implementation_choice"}
        if reason not in valid_reasons:
            raise ValueError(f"reason must be one of: {', '.join(sorted(valid_reasons))}.")

        return {
            "type": "user_input_required",
            "reason": reason,
            "question": question,
            "options": options,
            "recommended_option": recommended_option,
            "context": context,
        }


class CodeRun(Tool):
    def __init__(self):
        super().__init__()
        self.name = "code_run"
        self.description = "Run code in a specified working directory and return stdout, stderr, and exit code."
        self.input_schema = {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "description": "Code runtime to use.",
                    "enum": ["python", "javascript"],
                },
                "code": {
                    "type": "string",
                    "description": "Source code to execute.",
                },
                "root_dir": {
                    "type": "string",
                    "description": "Working directory for execution. Relative paths are resolved from the current workspace.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximum execution time in seconds.",
                    "minimum": 1,
                    "default": 30,
                },
            },
            "required": ["type", "code", "root_dir"],
            "additionalProperties": False,
        }

    def run(self, type, code, root_dir, timeout=30):
        runtime = str(type).strip().lower()
        if runtime in ("js", "javascripts"):
            runtime = "javascript"

        root_path = Path(root_dir)
        if not root_path.is_absolute():
            root_path = Path.cwd() / root_path

        if not root_path.exists():
            raise FileNotFoundError(f"Runtime root directory not found: {root_path}")
        if not root_path.is_dir():
            raise ValueError(f"Runtime root path is not a directory: {root_path}")

        timeout = int(timeout or 30)
        if timeout < 1:
            raise ValueError("timeout must be greater than or equal to 1.")

        command = self._build_command(runtime, code)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["NODE_DISABLE_COLORS"] = "1"

        try:
            completed = subprocess.run(
                command,
                input=code,
                cwd=str(root_path),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return {
                "type": runtime,
                "root_dir": str(root_path),
                "exit_code": completed.returncode,
                "timed_out": False,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "type": runtime,
                "root_dir": str(root_path),
                "exit_code": None,
                "timed_out": True,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
            }

    @staticmethod
    def _build_command(runtime, code):
        if runtime == "python":
            return [sys.executable, "-"]

        if runtime == "javascript":
            node_path = shutil.which("node")
            if not node_path:
                raise RuntimeError("JavaScript runtime not found: node is not installed or not in PATH.")
            return [node_path]

        raise ValueError("Unsupported code type. Use 'python' or 'javascript'.")



REGISTERED_GENERAL_TOOLS = [
    FileRead,
    FileWrite,
    FilePatch,
    AskUser,
    CodeRun,
]
