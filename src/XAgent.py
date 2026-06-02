import json
from typing import Any, Callable, Optional

from src.MemoryManagerAgent import MemoryManagerAgent
from src.message.MessageHandeler import LlmMessageHandeler, UserMessageHandeler
from src.model.ModelClient import ModelClient
from src.prompts.PromptLoader import SystemPromptLoader
from src.tools.ToolManager import ToolManager
from src.tools.browser_tools.BrowserBridge import get_browser_bridge


class XAgent:
    def __init__(
        self,
        model_key: Optional[str] = None,
        memory_model_key: Optional[str] = "minimax",
        config_path: str = "config.yaml",
        code_run_root_dir: Optional[str] = None,
        verbose: bool = False
    ):
        self.model_client = ModelClient(
            model_key=model_key,
            config_path=config_path,
        )
        self.memory_model_client = ModelClient(
            model_key=memory_model_key,
            config_path=config_path,
        )
        self.model_protocol = self.model_client.model_config["protocol"]
        self.memory_model_protocol = self.memory_model_client.model_config["protocol"]
        self.tool_protocol = self.model_protocol

        self.system_prompt = SystemPromptLoader(
            code_run_root_dir=code_run_root_dir,
        ).load()
        self.tool_manager = ToolManager(self.tool_protocol)
        self.user_message_handeler = UserMessageHandeler(self.tool_protocol)
        self.llm_message_handeler = LlmMessageHandeler(self.tool_protocol)
        self.memory_manager = MemoryManagerAgent(
            model_client=self.memory_model_client,
            protocol=self.tool_protocol,
            compact_protocol=self.memory_model_protocol,
            verbose=verbose,
        )

        # 调试模式：
        self.verbose = verbose
        self.browser_bridge = get_browser_bridge()
        try:
            self.browser_bridge.start()
        except Exception as exc:
            if self.verbose:
                print(f"Browser bridge failed to start: {exc}")

    @property
    def history(self) -> list[dict[str, Any]]:
        return self.memory_manager.history

    @property
    def full_history(self) -> list[dict[str, Any]]:
        return self.memory_manager.full_history

    def run(self, user_input: Any = None, **model_kwargs: Any):
        if user_input is None:
            return self.outer_loop(**model_kwargs)
        return self.inner_loop(user_input, **model_kwargs)

    def outer_loop(
        self,
        input_func: Callable[[str], str] = input,
        output_func: Callable[[str], None] = print,
        **model_kwargs: Any,
    ) -> None:
        while True:
            try:
                user_input = input_func("XAgent> ").strip()
            except (EOFError, KeyboardInterrupt):
                output_func("")
                break

            if not user_input:
                continue

            if user_input in {"/exit", "/quit", "exit", "quit"}:
                break

            try:
                response = self.inner_loop(user_input, **model_kwargs)
                if response:
                    output_func(response)
            except Exception as exc:
                output_func(f"Error: {str(exc)}")

    def inner_loop(self, user_input: Any, **model_kwargs: Any) -> str:
        self.memory_manager.append_user_message(
            self.user_message_handeler.handle(user_input)
        )

        while True:
            handled_message = self.llm_message_handeler.handle(
                self.model_client.stream_response(
                    self.memory_manager.get_history(),
                    system=self.system_prompt,
                    raw=True,
                    tools=self.tool_manager.get_tool_prompt(),
                    **model_kwargs,
                )
            )
            self.memory_manager.append_assistant_message(handled_message.assistant_message)

            if self.verbose:
                if handled_message.assistant_message:
                    print("```text_summary")
                    print(f"text_summary: {handled_message.assistant_message}")
                    print("```")
                if handled_message.tool_calls:
                    print("```tool_calls")
                    for tool_call in handled_message.tool_calls:
                        print(f"{tool_call.get('name')}({tool_call.get('input')})")
                    print("```")

            if handled_message.kind == "natural_language":
                return handled_message.content

            tool_result_messages = [
                self._execute_tool_call(tool_call)
                for tool_call in handled_message.tool_calls
            ]
            self._append_tool_result_messages(
                tool_result_messages,
                handled_message.tool_calls,
            )

            if self.verbose:
                if tool_result_messages:
                    print("```tool_result")
                    for tool_result_message in tool_result_messages:
                        print(self._extract_tool_result_content(tool_result_message))
                    print("```")

    def run_once(self, user_input: Any, **model_kwargs: Any) -> str:
        return self.inner_loop(user_input, **model_kwargs)

    def close(self) -> None:
        if hasattr(self, "browser_bridge"):
            self.browser_bridge.stop()

    def _execute_tool_call(self, tool_call: dict) -> dict:
        if tool_call.get("parse_error"):
            return self._build_tool_result_message(
                tool_call["id"],
                f"Failed to parse tool arguments: {tool_call['parse_error']}",
                is_error=True,
            )

        tool_name = tool_call["name"]
        tool_input = tool_call.get("input") or {}

        if tool_name == "ask_user":
            return self._execute_ask_user(tool_call["id"], tool_input)

        return self.tool_manager.execute(
            tool_use_id=tool_call["id"],
            tool_name=tool_name,
            tool_input=tool_input,
        )

    def _execute_ask_user(self, tool_use_id: str, tool_input: dict) -> dict:
        try:
            ask_request = self.tool_manager.tool_map["ask_user"].run(**tool_input)
            answer = self._ask_user(ask_request)
            return self._build_tool_result_message(
                tool_use_id,
                {
                    "answer": answer,
                },
            )
        except Exception as exc:
            return self._build_tool_result_message(
                tool_use_id,
                f"Error occurred while asking user: {str(exc)}",
                is_error=True,
            )

    def _ask_user(self, ask_request: dict) -> str:
        context = ask_request.get("context")
        options = ask_request.get("options") or []
        recommended_option = ask_request.get("recommended_option")

        print("\n[ask_user]")
        if context:
            print(context)
        print(ask_request["question"])
        for index, option in enumerate(options, start=1):
            marker = " (recommended)" if option == recommended_option else ""
            print(f"{index}. {option}{marker}")

        return input("> ").strip()

    def _append_tool_result_messages(
        self,
        tool_result_messages: list[dict],
        tool_calls: Optional[list[dict]] = None,
    ) -> None:
        self.memory_manager.append_tool_result_messages(
            tool_result_messages,
            tool_calls or [],
        )

    def _build_tool_result_message(
        self,
        tool_use_id: str,
        content: Any,
        is_error: bool = False,
    ) -> dict:
        content = self._serialize_tool_result(content)

        if self.tool_protocol == "openai":
            return {
                "role": "tool",
                "tool_call_id": tool_use_id,
                "content": content,
            }

        if self.tool_protocol == "anthropic":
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

        raise ValueError(f"Unsupported tool protocol: {self.tool_protocol}")

    @staticmethod
    def _serialize_tool_result(content: Any) -> str:
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False)

    @staticmethod
    def _extract_tool_result_content(tool_result_message: dict) -> str:
        content = tool_result_message.get("content")

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            result_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    result_parts.append(str(item.get("content", "")))
            return "\n".join(result_parts)

        return str(content)
