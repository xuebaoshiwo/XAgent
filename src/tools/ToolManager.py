import json

from src.tools.GeneralTool import REGISTERED_GENERAL_TOOLS, AskUser
from src.tools.browser_tools import REGISTERED_BROWSER_TOOLS


class ToolManager:
    def __init__(self, protocal: str):
        self.protocal = protocal
        if protocal not in ["openai", "anthropic"]:
            raise ValueError(f"Unsupported tool protocol: {self.protocal}")
        self.tool_map = {}

        for tool_cls in [*REGISTERED_GENERAL_TOOLS, *REGISTERED_BROWSER_TOOLS]:
            tool = tool_cls()
            self.tool_map[tool.name] = tool

        # ask_user
        self.ask_user = AskUser()

    def add_tools(self, tool_category: str):
        # TODO: Load domain-specific tools later.
        pass

    def get_tool_prompt(self):
        if self.protocal == "openai":
            return [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in self.tool_map.values()
            ]

        if self.protocal == "anthropic":
            return [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in self.tool_map.values()
            ]

        raise ValueError(f"Unsupported tool protocol: {self.protocal}")
    
    def execute_ask_user(self, tool_use_id: str, tool_input: dict):
        try:
            content = self.ask_user(**tool_input)
        except Exception as e:
            content = f"Error occurred while executing tool ask_user: {str(e)}"

    def execute(self, tool_use_id: str, tool_name: str, tool_input: dict):
        called_tool = self.tool_map.get(tool_name)
        is_error = False

        if not called_tool:
            content = f"Tool {tool_name} not found"
            is_error = True
        else:
            try:
                content = called_tool.run(**(tool_input or {}))
            except Exception as e:
                error_text = str(e) or repr(e) or type(e).__name__
                content = f"Error occurred while executing tool {tool_name}: {error_text}"
                is_error = True

        content = self._serialize_tool_result(content)

        if self.protocal == "openai":
            return {
                "role": "tool",
                "tool_call_id": tool_use_id,
                "content": content,
            }

        if self.protocal == "anthropic":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                        "is_error": is_error,
                    }
                ],
            }

        raise ValueError(f"Unsupported tool protocol: {self.protocal}")

    @staticmethod
    def _serialize_tool_result(content):
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False)
