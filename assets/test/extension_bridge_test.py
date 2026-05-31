import argparse
import asyncio
import json
import mimetypes
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import websockets


ROOT = Path(__file__).resolve().parent
DEFAULT_WS_HOST = "127.0.0.1"
DEFAULT_WS_PORT = 8765
DEFAULT_HTTP_PORT = 8766


class QuietHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_http_server(port: int) -> ThreadingHTTPServer:
    mimetypes.add_type("text/html", ".html")
    handler = lambda *args, **kwargs: QuietHandler(*args, directory=str(ROOT), **kwargs)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class ExtensionSession:
    def __init__(self, websocket: Any):
        self.websocket = websocket
        self.pending: dict[str, asyncio.Future] = {}
        self.messages: list[dict[str, Any]] = []
        self._counter = 0

    async def reader(self) -> None:
        async for raw in self.websocket:
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                print(f"[bridge] invalid json from extension: {raw!r}")
                continue

            self.messages.append(message)
            message_type = message.get("type")
            if message_type in {"hello", "ping", "pong"}:
                print(f"[extension] {json.dumps(message, ensure_ascii=False)}")
                if message_type == "ping":
                    await self.websocket.send(json.dumps({
                        "type": "pong",
                        "id": message.get("id"),
                        "ts": now_ms(),
                    }))
                continue

            if message_type == "response":
                future = self.pending.pop(str(message.get("id")), None)
                if future and not future.done():
                    future.set_result(message)
                else:
                    print(f"[bridge] unexpected response: {json.dumps(message, ensure_ascii=False)}")
                continue

            print(f"[extension] {json.dumps(message, ensure_ascii=False)}")

    async def command(
        self,
        action: str,
        payload: Optional[dict[str, Any]] = None,
        tab_id: Optional[int] = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        self._counter += 1
        request_id = f"test-{self._counter}"
        request: dict[str, Any] = {
            "id": request_id,
            "action": action,
            "payload": payload or {},
        }
        if tab_id is not None:
            request["tab_id"] = tab_id

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self.pending[request_id] = future

        print(f"[bridge -> extension] {json.dumps(request, ensure_ascii=False)}")
        await self.websocket.send(json.dumps(request))
        response = await asyncio.wait_for(future, timeout=timeout)
        print(f"[extension -> bridge] {json.dumps(response, ensure_ascii=False)[:1200]}")

        if not response.get("ok"):
            error = response.get("error") or {}
            raise RuntimeError(f"{action} failed: {error.get('code')}: {error.get('message')}")
        return response.get("data") or {}


def now_ms() -> int:
    return int(asyncio.get_event_loop().time() * 1000)


async def run_e2e(session: ExtensionSession, http_port: int) -> None:
    page_url = f"http://127.0.0.1:{http_port}/test_page.html?t={now_ms()}"

    print("\n[test] status")
    await session.command("status")

    print("\n[test] tabs")
    await session.command("tabs")

    print("\n[test] new_tab")
    new_tab = await session.command("new_tab", {"url": page_url, "active": True})
    tab_id = int(new_tab["tab"]["id"])
    await asyncio.sleep(1.0)

    print("\n[test] snapshot")
    snapshot = await session.command("snapshot", {
        "max_elements": 80,
        "max_text_chars": 2000,
    }, tab_id=tab_id)
    element_count = len(snapshot.get("elements", []))
    print(f"[assert] snapshot title={snapshot.get('title')!r}, elements={element_count}")
    if "XAgent Browser Extension Test" not in snapshot.get("title", ""):
        raise AssertionError("snapshot did not read the expected page title")
    if element_count < 4:
        raise AssertionError("snapshot returned too few interactive elements")
    frame_elements = [element for element in snapshot.get("elements", []) if element.get("frame_id")]
    print(f"[assert] iframe elements={len(frame_elements)}")
    if len(frame_elements) < 2:
      raise AssertionError("snapshot did not include expected iframe elements")
    iframe_input = find_element(frame_elements, selector="#iframe-input")
    iframe_button = find_element(frame_elements, selector="#iframe-button")
    if not iframe_input or not iframe_button:
        raise AssertionError("snapshot did not include iframe input/button refs")

    print("\n[test] type into input")
    type_input = await session.command("type", {
        "selector": "#name-input",
        "text_to_type": "Ada Lovelace",
        "after_click_delay_ms": 100,
    }, tab_id=tab_id)
    assert_human_type(type_input)

    print("\n[test] type into textarea")
    type_note = await session.command("type", {
        "selector": "#note-input",
        "text_to_type": "browser extension e2e",
        "after_click_delay_ms": 100,
    }, tab_id=tab_id)
    assert_human_type(type_note)

    print("\n[test] click submit")
    click_result = await session.command("click", {"selector": "#submit-button"}, tab_id=tab_id)
    assert_human_click(click_result)
    await asyncio.sleep(0.3)

    print("\n[test] eval result")
    eval_result = await session.command("eval", {
        "expression": "document.querySelector('#result').textContent",
    }, tab_id=tab_id)
    result_text = eval_result.get("result")
    print(f"[assert] result={result_text!r}")
    if "Ada Lovelace" not in str(result_text):
        raise AssertionError("form result did not include typed input")

    print("\n[test] type into iframe input")
    iframe_type = await session.command("type", {
        "ref": iframe_input["ref"],
        "text_to_type": "inside iframe",
        "after_click_delay_ms": 100,
    }, tab_id=tab_id)
    assert_human_type(iframe_type)
    if iframe_type.get("target", {}).get("frame_id") == 0:
        raise AssertionError("iframe type target did not preserve frame id")

    print("\n[test] click iframe button")
    iframe_click = await session.command("click", {"ref": iframe_button["ref"]}, tab_id=tab_id)
    print(f"[assert] iframe click mode={iframe_click.get('input_mode')}")
    if iframe_click.get("input_mode") != "frame_js_fallback":
        raise AssertionError("iframe click did not use frame fallback mode")

    print("\n[test] eval iframe result")
    iframe_eval = await session.command("eval", {
        "expression": "document.querySelector('#test-frame').contentWindow.document.querySelector('#iframe-result').textContent",
    }, tab_id=tab_id)
    iframe_result = iframe_eval.get("result")
    print(f"[assert] iframe result={iframe_result!r}")
    if "inside iframe" not in str(iframe_result):
        raise AssertionError("iframe result did not include typed input")

    print("\n[test] scroll")
    await session.command("scroll", {"direction": "down", "pixels": 900}, tab_id=tab_id)

    print("\n[test] screenshot")
    screenshot = await session.command("screenshot", {"format": "png"}, tab_id=tab_id)
    data = screenshot.get("data") or ""
    print(f"[assert] screenshot base64 chars={len(data)}")
    if len(data) < 100:
        raise AssertionError("screenshot payload is unexpectedly small")

    print("\n[test] PASS extension e2e completed")


def assert_human_click(result: dict[str, Any]) -> None:
    print(
        "[assert] click mode={mode}, steps={steps}, press_ms={press}".format(
            mode=result.get("input_mode"),
            steps=result.get("movement_steps"),
            press=result.get("press_duration_ms"),
        )
    )
    if result.get("input_mode") != "human_like":
        raise AssertionError("click did not use human_like mode")
    if int(result.get("movement_steps") or 0) < 8:
        raise AssertionError("click movement path had too few steps")
    if int(result.get("press_duration_ms") or 0) < 30:
        raise AssertionError("click press duration was too short")


def assert_human_type(result: dict[str, Any]) -> None:
    print(
        "[assert] type mode={mode}, events={events}, delay_ms={delay}".format(
            mode=result.get("input_mode"),
            events=result.get("input_events"),
            delay=result.get("total_delay_ms"),
        )
    )
    if result.get("input_mode") != "human_like":
        raise AssertionError("type did not use human_like mode")
    if int(result.get("input_events") or 0) < int(result.get("characters") or 0):
        raise AssertionError("type emitted fewer events than characters")
    if int(result.get("total_delay_ms") or 0) <= 0:
        raise AssertionError("type did not include human-like delay")


def find_element(elements: list[dict[str, Any]], selector: str) -> Optional[dict[str, Any]]:
    for element in elements:
        if element.get("selector") == selector:
            return element
    return None


async def serve_once(args: argparse.Namespace) -> int:
    connected = asyncio.Event()
    result: dict[str, Any] = {"exit_code": None}

    async def handler(websocket: Any, path: Optional[str] = None) -> None:
        request_path = path
        if request_path is None and hasattr(websocket, "request"):
            request_path = getattr(websocket.request, "path", None)
        print(f"[bridge] extension connected path={request_path!r}")
        connected.set()
        session = ExtensionSession(websocket)
        reader_task = asyncio.create_task(session.reader())
        try:
            await asyncio.sleep(args.hello_wait)
            await run_e2e(session, args.http_port)
            result["exit_code"] = 0
        except Exception as error:
            result["exit_code"] = 1
            print(f"[test] FAIL {type(error).__name__}: {error}")
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(handler, args.ws_host, args.ws_port):
        print(f"[bridge] listening ws://{args.ws_host}:{args.ws_port}/browser")
        print(f"[http] serving http://127.0.0.1:{args.http_port}/test_page.html")
        try:
            await asyncio.wait_for(connected.wait(), timeout=args.connect_timeout)
        except asyncio.TimeoutError:
            print("[test] FAIL no extension connected before timeout")
            print("[hint] Reload the unpacked extension or confirm it was loaded from assets\\browser_extension.")
            return 2

        while result["exit_code"] is None:
            await asyncio.sleep(0.1)
        return int(result["exit_code"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run XAgent browser extension E2E test bridge.")
    parser.add_argument("--ws-host", default=DEFAULT_WS_HOST)
    parser.add_argument("--ws-port", type=int, default=DEFAULT_WS_PORT)
    parser.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT)
    parser.add_argument("--connect-timeout", type=float, default=45.0)
    parser.add_argument("--hello-wait", type=float, default=0.5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server = start_http_server(args.http_port)
    try:
        return asyncio.run(serve_once(args))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
