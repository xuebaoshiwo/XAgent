import base64
import time
from pathlib import Path
from typing import Any, Optional

from src.tools.Tool import Tool
from src.tools.browser_tools.BrowserBridge import get_browser_bridge


def _truncate(value: Any, max_chars: int) -> str:
    text = "" if value is None else str(value)
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def _positive_int(value: Any, default: int, minimum: int = 1) -> int:
    if value is None:
        return default
    value = int(value)
    if value < minimum:
        raise ValueError(f"value must be >= {minimum}")
    return value


def _command(action: str, payload: Optional[dict[str, Any]] = None, tab_id: Optional[int] = None, timeout: float = 20.0):
    return get_browser_bridge().call(action, payload or {}, tab_id=tab_id, timeout=timeout)


_ACTION_TEXT_HINTS = (
    "购买", "领券", "购物车", "立即", "提交", "确认", "支付", "付款", "下单",
    "确定", "保存", "登录", "搜索", "下一步", "加入", "选择", "收藏",
    "buy", "cart", "submit", "confirm", "pay", "order", "next", "search",
)
_PRIMARY_ROLES = {"button", "textbox", "combobox", "checkbox", "radio", "search", "slider"}
_SECONDARY_ROLES = {"link", "menuitem", "tab", "option"}
_PRIMARY_TAGS = {"button", "input", "textarea", "select"}


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _element_area(element: dict[str, Any]) -> int:
    rect = element.get("rect") or {}
    return int(rect.get("width") or 0) * int(rect.get("height") or 0)


def _element_score(element: dict[str, Any], original_index: int) -> tuple[int, int, int]:
    text = _norm_text(element.get("text"))
    text_len = len(text)
    role = str(element.get("role") or "").lower()
    tag = str(element.get("tag") or "").lower()
    signals = element.get("signals") or {}
    area = _element_area(element)
    score = 0

    if tag in _PRIMARY_TAGS:
        score += 80
    if role in _PRIMARY_ROLES:
        score += 70
    elif role in _SECONDARY_ROLES:
        score += 45
    if signals.get("native"):
        score += 55
    if signals.get("onclick"):
        score += 65
    if signals.get("pointer"):
        score += 50
    if signals.get("attr_keyword"):
        score += 35
    if any(hint.lower() in text.lower() for hint in _ACTION_TEXT_HINTS):
        score += 45

    if 0 < text_len <= 80:
        score += 25
    elif text_len <= 180:
        score += 10
    elif text_len > 900:
        score -= 90
    elif text_len > 350:
        score -= 45

    if 60 <= area <= 180_000:
        score += 12
    elif area > 450_000:
        score -= 65
    if element.get("disabled"):
        score -= 80

    return score, -text_len, -original_index


def _is_container_duplicate(candidate_text: str, selected_texts: list[str]) -> bool:
    if len(candidate_text) < 80:
        return False
    lowered = candidate_text.lower()
    for selected in selected_texts:
        if len(selected) >= 6 and selected.lower() in lowered and len(candidate_text) > len(selected) * 3:
            return True
    return False


def _rank_snapshot_elements(raw_elements: list[dict[str, Any]], include_empty_elements: bool) -> list[dict[str, Any]]:
    candidates = []
    for index, element in enumerate(raw_elements):
        text = _norm_text(element.get("text"))
        if not include_empty_elements and not text:
            continue
        candidates.append((_element_score(element, index), index, element, text))

    candidates.sort(key=lambda item: item[0], reverse=True)
    ranked = []
    selected_texts: list[str] = []
    seen_keys = set()
    for _, _, element, text in candidates:
        role = str(element.get("role") or "")
        frame = str(element.get("frame_ref") or "")
        key = (frame, role, text[:220])
        if text and key in seen_keys:
            continue
        if text and _is_container_duplicate(text, selected_texts):
            continue
        ranked.append(element)
        if text:
            seen_keys.add(key)
            selected_texts.append(text)
    return ranked


class BrowserStatus(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_status"
        self.description = "Start bridge, wait briefly for the Chrome extension, and report connection status."
        self.input_schema = {
            "type": "object",
            "properties": {
                "connect_timeout": {
                    "type": "number",
                    "description": "Seconds to wait for the extension to connect.",
                    "minimum": 0,
                    "default": 3,
                },
            },
            "additionalProperties": False,
        }

    def run(self, connect_timeout=3):
        bridge = get_browser_bridge()
        try:
            browser_status = bridge.call(
                "status",
                timeout=3,
                connect_timeout=float(connect_timeout or 0),
            )
        except Exception as exc:
            status = bridge.local_status()
            status["browser_error"] = str(exc)
            return status

        status = bridge.local_status()
        status["browser"] = browser_status
        return status


class BrowserTabs(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_tabs"
        self.description = "List Chrome tabs."
        self.input_schema = {
            "type": "object",
            "properties": {
                "max_tabs": {"type": "integer", "minimum": 1, "default": 50},
                "max_title_chars": {"type": "integer", "minimum": 1, "default": 120},
                "max_url_chars": {"type": "integer", "minimum": 1, "default": 160},
            },
            "additionalProperties": False,
        }

    def run(self, max_tabs=50, max_title_chars=120, max_url_chars=160):
        data = _command("tabs", timeout=8)
        max_tabs = _positive_int(max_tabs, 50)
        tabs = []
        for window in data.get("windows", []):
            for tab in window.get("tabs", []):
                if len(tabs) >= max_tabs:
                    break
                tabs.append({
                    "id": tab.get("id"),
                    "window_id": tab.get("window_id"),
                    "active": tab.get("active"),
                    "title": _truncate(tab.get("title"), int(max_title_chars)),
                    "url": _truncate(tab.get("url"), int(max_url_chars)),
                })
        return {
            "tabs": tabs,
            "truncated": sum(len(window.get("tabs", [])) for window in data.get("windows", [])) > len(tabs),
        }


class BrowserOpen(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_open"
        self.description = "Open a URL in a new Chrome tab."
        self.input_schema = {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to open."},
                "active": {"type": "boolean", "default": True},
                "wait_ms": {"type": "integer", "minimum": 0, "default": 500},
            },
            "required": ["url"],
            "additionalProperties": False,
        }

    def run(self, url, active=True, wait_ms=500):
        result = _command("new_tab", {"url": url, "active": active}, timeout=10)
        if wait_ms:
            time.sleep(int(wait_ms) / 1000)
        return result


class BrowserNavigate(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_navigate"
        self.description = "Navigate a Chrome tab to a URL."
        self.input_schema = {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to load."},
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
                "active": {"type": "boolean", "default": True},
                "wait_ms": {"type": "integer", "minimum": 0},
            },
            "required": ["url"],
            "additionalProperties": False,
        }

    def run(self, url, tab_id=None, active=True, wait_ms=None):
        payload = {"url": url, "active": active}
        if wait_ms is not None:
            payload["wait_ms"] = int(wait_ms)
        return _command("navigate", payload, tab_id=tab_id, timeout=12)


class BrowserSnapshot(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_snapshot"
        self.description = (
            "Return page text and elements. Prefer compact mode. If the target "
            "element is missing or text is truncated, first increase max_item or "
            "max_text_char; use detail='all' only as a fallback."
        )
        self.input_schema = {
            "type": "object",
            "properties": {
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
                "view": {"type": "string", "enum": ["both", "elements", "text"], "default": "both"},
                "max_item": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 80,
                    "description": (
                        "Maximum elements returned in compact mode. If the target "
                        "element is missing, increase this value before using all."
                    ),
                },
                "max_text_char": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 1200,
                    "description": (
                        "Maximum page text characters returned in compact mode. If "
                        "important text is truncated and you need the full content, "
                        "increase this value before using all."
                    ),
                },
                "detail": {
                    "type": "string",
                    "enum": ["compact", "all"],
                    "default": "compact",
                    "description": (
                        "Use compact first. If the target is missing or text is "
                        "truncated, increase max_item/max_text_char before using all."
                    ),
                },
            },
            "additionalProperties": False,
        }

    def run(
        self,
        tab_id=None,
        view="both",
        max_item=80,
        max_text_char=1200,
        detail="compact",
    ):
        if detail not in {"compact", "all"}:
            raise ValueError("detail must be 'compact' or 'all'.")

        max_text_char = _positive_int(max_text_char, 1200, minimum=0)
        max_item = _positive_int(max_item, 80, minimum=0)
        is_all_detail = detail == "all"
        request_payload = (
            {
                "element_strategy": "all",
                "raw_text_chars": 1000000,
                "raw_element_limit": 100000,
                "max_scan_elements": 100000,
            }
            if is_all_detail
            else {
                "element_strategy": "interactive",
                "raw_text_chars": max(max_text_char, 30000),
                "raw_element_limit": 2500,
                "max_scan_elements": 10000,
            }
        )
        raw = _command(
            "snapshot",
            request_payload,
            tab_id=tab_id,
            timeout=15,
        )
        result = {
            "url": raw.get("url"),
            "title": raw.get("title"),
        }
        if view in ("both", "text"):
            raw_text = raw.get("text", "")
            if is_all_detail:
                result["text"] = raw_text
                result["text_truncated"] = len(str(raw_text)) >= 1000000
            else:
                result["text"] = _truncate(raw_text, max_text_char)
                result["text_truncated"] = len(str(raw_text)) > max_text_char
        if view in ("both", "elements"):
            if is_all_detail:
                result["elements"] = raw.get("elements", [])
                result["elements_truncated"] = bool(raw.get("truncated_elements"))
            else:
                raw_elements = _rank_snapshot_elements(
                    raw.get("elements", []),
                    False,
                )
                elements = raw_elements[:max_item]
                result["elements"] = [
                    self._compact_element(
                        element,
                        120,
                        False,
                        False,
                    )
                    for element in elements
                ]
                result["elements_truncated"] = len(raw_elements) > len(elements) or bool(raw.get("truncated_elements"))
        result["frames"] = [
            {
                "frame_id": frame.get("frame_id"),
                "frame_ref": frame.get("frame_ref"),
                "is_top": frame.get("is_top"),
                "url": _truncate(frame.get("url"), 160),
                "title": _truncate(frame.get("title"), 100),
                "element_count": frame.get("element_count"),
            }
            for frame in raw.get("frames", [])
        ]
        inaccessible_iframes = [
            iframe for iframe in raw.get("inaccessible_iframes", [])
            if not self._iframe_has_accessible_snapshot(iframe, raw.get("frames", []))
        ]
        if inaccessible_iframes:
            result["inaccessible_iframes"] = inaccessible_iframes
        return result

    @staticmethod
    def _compact_element(element, max_text_chars, include_rect, include_selector):
        compact = {
            "ref": element.get("ref"),
            "role": element.get("role"),
            "text": _truncate(element.get("text", ""), max_text_chars),
        }
        if include_selector:
            compact["selector"] = element.get("selector")
        if element.get("frame_ref") and element.get("frame_ref") != "top":
            compact["frame_ref"] = element.get("frame_ref")
        if element.get("disabled"):
            compact["disabled"] = True
        if include_rect:
            compact["rect"] = element.get("rect")
        return compact

    @staticmethod
    def _iframe_has_accessible_snapshot(iframe, frames):
        src = str(iframe.get("url") or "")
        if not src:
            return False
        for frame in frames:
            if frame.get("is_top"):
                continue
            frame_url = str(frame.get("url") or "")
            if frame_url == src or frame_url.endswith(src) or frame_url.endswith("/" + src):
                return True
        return False


class BrowserClick(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_click"
        self.description = "Click an element by ref from browser_snapshot or by CSS selector. Text lookup is intentionally unsupported; use browser_snapshot first."
        self.input_schema = {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "Element ref from browser_snapshot."},
                "selector": {"type": "string", "description": "CSS selector."},
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
                "exact": {"type": "boolean", "default": False},
                "mode": {"type": "string", "enum": ["human_like", "fast"], "default": "human_like"},
                "disable_js_fallback": {
                    "type": "boolean",
                    "description": "Disable element.click() fallback when Chrome debugger is unavailable.",
                    "default": False,
                },
            },
            "additionalProperties": False,
            "anyOf": [
                {"required": ["ref"]},
                {"required": ["selector"]},
            ],
        }

    def run(
        self,
        ref=None,
        selector=None,
        tab_id=None,
        exact=False,
        mode="human_like",
        disable_js_fallback=False,
        **kwargs,
    ):
        if kwargs.get("text") is not None:
            raise ValueError("browser_click no longer supports text lookup. Use browser_snapshot to get a ref or selector first.")
        if not ref and not selector:
            raise ValueError("browser_click requires ref or selector.")

        payload = {
            "ref": ref,
            "selector": selector,
            "exact": exact,
            "mode": mode,
            "disable_js_fallback": disable_js_fallback,
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        return _command("click", payload, tab_id=tab_id, timeout=20)


class BrowserType(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_type"
        self.description = "Type text into the focused or target element."
        self.input_schema = {
            "type": "object",
            "properties": {
                "text_to_type": {"type": "string", "description": "Text to type."},
                "ref": {"type": "string", "description": "Element ref from browser_snapshot."},
                "selector": {"type": "string", "description": "CSS selector."},
                "text": {"type": "string", "description": "Target element text."},
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
                "mode": {"type": "string", "enum": ["human_like", "fast"], "default": "human_like"},
                "typo_rate": {"type": "number", "minimum": 0, "maximum": 0.18, "default": 0},
            },
            "required": ["text_to_type"],
            "additionalProperties": False,
        }

    def run(
        self,
        text_to_type,
        ref=None,
        selector=None,
        text=None,
        tab_id=None,
        mode="human_like",
        typo_rate=0,
    ):
        payload = {
            "text_to_type": text_to_type,
            "ref": ref,
            "selector": selector,
            "text": text,
            "mode": mode,
            "typo_rate": typo_rate,
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        return _command("type", payload, tab_id=tab_id, timeout=30)


class BrowserPress(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_press"
        self.description = "Press a key in Chrome."
        self.input_schema = {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Key, e.g. Enter, Tab, Escape, Ctrl+L."},
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
            },
            "required": ["key"],
            "additionalProperties": False,
        }

    def run(self, key, tab_id=None):
        return _command("press", {"key": key}, tab_id=tab_id, timeout=8)


class BrowserScroll(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_scroll"
        self.description = "Scroll the page or over an element."
        self.input_schema = {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["down", "up"], "default": "down"},
                "pixels": {"type": "integer", "minimum": 1, "default": 700},
                "ref": {"type": "string", "description": "Optional element ref."},
                "selector": {"type": "string", "description": "Optional CSS selector."},
                "text": {"type": "string", "description": "Optional element text."},
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
            },
            "additionalProperties": False,
        }

    def run(self, direction="down", pixels=700, ref=None, selector=None, text=None, tab_id=None):
        payload = {
            "direction": direction,
            "pixels": int(pixels),
            "ref": ref,
            "selector": selector,
            "text": text,
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        return _command("scroll", payload, tab_id=tab_id, timeout=10)


class BrowserEval(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_eval"
        self.description = "Run page JavaScript in Chrome."
        self.input_schema = {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "JavaScript expression."},
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
            },
            "required": ["expression"],
            "additionalProperties": False,
        }

    def run(self, expression, tab_id=None):
        return _command(
            "eval",
            {"expression": expression},
            tab_id=tab_id,
            timeout=10,
        )


class BrowserScreenshot(Tool):
    def __init__(self):
        super().__init__()
        self.name = "browser_screenshot"
        self.description = "Capture a screenshot; returns a file path by default."
        self.input_schema = {
            "type": "object",
            "properties": {
                "tab_id": {"type": "integer", "description": "Tab id. Defaults to active tab."},
                "path": {"type": "string", "description": "PNG output path."},
                "return_base64": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        }

    def run(self, tab_id=None, path=None, return_base64=False):
        data = _command("screenshot", {"format": "png"}, tab_id=tab_id, timeout=15)
        image_base64 = data.get("data") or ""
        output_path = Path(path) if path else Path("memory/browser_screenshots/latest.png")
        if not output_path.is_absolute():
            output_path = Path.cwd() / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(base64.b64decode(image_base64))
        result = {
            "path": str(output_path),
            "format": "png",
            "bytes": output_path.stat().st_size,
        }
        if return_base64:
            result["base64"] = image_base64
        return result


REGISTERED_BROWSER_TOOLS = [
    BrowserStatus,
    BrowserTabs,
    BrowserOpen,
    BrowserNavigate,
    BrowserSnapshot,
    BrowserClick,
    BrowserType,
    BrowserPress,
    BrowserScroll,
    BrowserEval,
    BrowserScreenshot,
]
