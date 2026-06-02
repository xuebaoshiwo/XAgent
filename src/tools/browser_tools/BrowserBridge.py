import asyncio
import concurrent.futures
import json
import subprocess
import threading
import time
from typing import Any, Optional

import websockets


class BrowserBridge:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.host = host
        self.port = port
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self._start_error: Optional[BaseException] = None
        self._websocket = None
        self._connected_event: Optional[asyncio.Event] = None
        self._pending = {}
        self._counter = 0
        self._hello = None
        self._last_message_at = None
        self._server = None
        self._lock = threading.Lock()

    def start(self, timeout: float = 5.0) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._started.clear()
            self._start_error = None
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

        if not self._started.wait(timeout):
            raise RuntimeError("Browser bridge did not start in time.")
        if self._start_error:
            owner = self._describe_port_owner()
            detail = f" {owner}" if owner else ""
            raise RuntimeError(f"Browser bridge failed to start: {self._start_error}.{detail}")

    def call(
        self,
        action: str,
        payload: Optional[dict[str, Any]] = None,
        tab_id: Optional[int] = None,
        timeout: float = 20.0,
        connect_timeout: float = 15.0,
    ) -> dict[str, Any]:
        self.start()
        future = asyncio.run_coroutine_threadsafe(
            self._call(action, payload or {}, tab_id, timeout, connect_timeout),
            self._loop,
        )
        try:
            return future.result(timeout + connect_timeout + 2.0)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(f"Browser command timed out: {action}") from exc

    def local_status(self) -> dict[str, Any]:
        self.start()
        connected = bool(self._websocket and not self._is_closed(self._websocket))
        return {
            "bridge_url": f"ws://{self.host}:{self.port}/browser",
            "server_running": True,
            "extension_connected": connected,
            "last_message_at": self._last_message_at,
            "hello": self._hello,
        }

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._connected_event = asyncio.Event()
        try:
            server = self._loop.run_until_complete(
                websockets.serve(self._handler, self.host, self.port)
            )
            self._server = server
        except BaseException as exc:
            self._start_error = exc
            self._started.set()
            return

        self._started.set()
        try:
            self._loop.run_forever()
        finally:
            self._server = None
            server.close()
            self._loop.run_until_complete(server.wait_closed())
            self._loop.close()

    async def _handler(self, websocket: Any, path: Optional[str] = None) -> None:
        old_websocket = self._websocket
        if old_websocket and not self._is_closed(old_websocket):
            await old_websocket.close()
        self._websocket = websocket
        self._connected_event.set()
        try:
            async for raw_message in websocket:
                await self._handle_message(websocket, raw_message)
        finally:
            if self._websocket is websocket:
                self._websocket = None
                self._connected_event.clear()
                self._fail_pending("Browser extension disconnected.")

    async def _handle_message(self, websocket: Any, raw_message: str) -> None:
        self._last_message_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            message = json.loads(raw_message)
        except json.JSONDecodeError:
            return

        message_type = message.get("type")
        if message_type == "hello":
            self._hello = message
            return

        if message_type == "ping":
            await websocket.send(json.dumps({
                "type": "pong",
                "id": message.get("id"),
                "ts": int(time.time() * 1000),
            }))
            return

        if message_type == "response":
            request_id = str(message.get("id"))
            future = self._pending.pop(request_id, None)
            if future and not future.done():
                future.set_result(message)

    def _fail_pending(self, message: str) -> None:
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(ConnectionError(message))
        self._pending.clear()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            if not loop or not thread or not thread.is_alive():
                return

        future = asyncio.run_coroutine_threadsafe(self._shutdown(), loop)
        try:
            future.result(timeout)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout)

    async def _shutdown(self) -> None:
        if self._websocket and not self._is_closed(self._websocket):
            await self._websocket.close()
        self._websocket = None
        self._connected_event.clear()
        self._fail_pending("Browser bridge stopped.")

    async def _call(
        self,
        action: str,
        payload: dict[str, Any],
        tab_id: Optional[int],
        timeout: float,
        connect_timeout: float,
    ) -> dict[str, Any]:
        await self._wait_connected(connect_timeout)
        self._counter += 1
        request_id = f"browser-tool-{self._counter}"
        request = {
            "id": request_id,
            "action": action,
            "payload": payload,
        }
        if tab_id is not None:
            request["tab_id"] = int(tab_id)

        future = self._loop.create_future()
        self._pending[request_id] = future
        await self._websocket.send(json.dumps(request, ensure_ascii=False))
        try:
            response = await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._pending.pop(request_id, None)
            raise TimeoutError(
                f"Browser command timed out after {timeout:.1f}s waiting for extension response: {action}"
            ) from exc
        if not response.get("ok"):
            error = response.get("error") or {}
            code = error.get("code") or "browser_error"
            message = error.get("message") or json.dumps(error or response, ensure_ascii=False)
            raise RuntimeError(f"{code}: {message}")
        return response.get("data") or {}

    async def _wait_connected(self, timeout: float) -> None:
        if self._websocket and not self._is_closed(self._websocket):
            return
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                "Browser extension is not connected. Load/reload assets/browser_extension in Chrome."
            ) from exc

    @staticmethod
    def _is_closed(websocket: Any) -> bool:
        if hasattr(websocket, "closed"):
            return bool(websocket.closed)
        state = getattr(websocket, "state", None)
        return str(state).upper().endswith("CLOSED")

    def _describe_port_owner(self) -> str:
        try:
            command = (
                f"Get-NetTCPConnection -LocalPort {int(self.port)} -State Listen "
                "-ErrorAction SilentlyContinue | "
                "Select-Object -First 1 -ExpandProperty OwningProcess"
            )
            completed = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
            )
        except Exception:
            return ""

        pid_text = completed.stdout.strip()
        if not pid_text:
            return ""
        return f"Port {self.port} is already owned by process {pid_text}."


_BRIDGE = BrowserBridge()


def get_browser_bridge() -> BrowserBridge:
    return _BRIDGE
