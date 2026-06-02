"use strict";

const BRIDGE_URL = "ws://127.0.0.1:8765/browser";
const PROTOCOL_VERSION = "0.1.4";
const DEBUGGER_PROTOCOL_VERSION = "1.3";
const DEFAULT_POINTER_POSITION = { x: 80, y: 120 };
const COMMAND_TIMEOUT_MS = {
  status: 5000,
  tabs: 8000,
  activate_tab: 8000,
  new_tab: 10000,
  navigate: 12000,
  snapshot: 14000,
  click: 18000,
  type: 28000,
  press: 8000,
  scroll: 10000,
  eval: 10000,
  screenshot: 14000
};
const CHROME_API_TIMEOUT_MS = 8000;
const DEBUGGER_API_TIMEOUT_MS = 6000;
const RECONNECT_ALARM_NAME = "xagent_bridge_reconnect";
const RECONNECT_INTERVAL_MS = 2000;

let socket = null;
let keepAliveTimer = null;
let lastConnectedAt = null;
let reconnectAlarmScheduled = false;
let lastPointerPosition = { ...DEFAULT_POINTER_POSITION };

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function withTimeout(promise, timeoutMs, code, message) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) {
        return;
      }
      settled = true;
      reject(commandError(code, message, true));
    }, timeoutMs);

    Promise.resolve(promise).then(
      (value) => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(timer);
        resolve(value);
      },
      (error) => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(timer);
        reject(error);
      }
    );
  });
}

function commandTimeoutMs(action, payload = {}) {
  const explicitTimeout = Number(payload.timeout_ms || payload.command_timeout_ms || 0);
  if (explicitTimeout > 0) {
    return explicitTimeout;
  }
  return COMMAND_TIMEOUT_MS[action] || 15000;
}

function isSocketOpen() {
  return socket && socket.readyState === WebSocket.OPEN;
}

function sendToBridge(message) {
  if (!isSocketOpen()) {
    return false;
  }
  socket.send(JSON.stringify(message));
  return true;
}

function scheduleReconnect() {
  if (reconnectAlarmScheduled) {
    return;
  }
  reconnectAlarmScheduled = true;
  chrome.alarms.create(RECONNECT_ALARM_NAME, {
    when: Date.now() + RECONNECT_INTERVAL_MS
  });
}

function startKeepAlive() {
  stopKeepAlive();
  keepAliveTimer = setInterval(() => {
    sendToBridge({
      type: "ping",
      source: "xagent_browser_extension",
      ts: Date.now()
    });
  }, 20000);
}

function stopKeepAlive() {
  if (keepAliveTimer) {
    clearInterval(keepAliveTimer);
    keepAliveTimer = null;
  }
}

function connectBridge() {
  if (socket && [WebSocket.OPEN, WebSocket.CONNECTING].includes(socket.readyState)) {
    return;
  }

  socket = new WebSocket(BRIDGE_URL);

  socket.onopen = () => {
    reconnectAlarmScheduled = false;
    chrome.alarms.clear(RECONNECT_ALARM_NAME);
    lastConnectedAt = new Date().toISOString();
    startKeepAlive();
    sendToBridge({
      type: "hello",
      source: "xagent_browser_extension",
      protocol_version: PROTOCOL_VERSION,
      extension_id: chrome.runtime.id,
      capabilities: [
        "status",
        "tabs",
        "activate_tab",
        "new_tab",
        "navigate",
        "snapshot",
        "click",
        "type",
        "press",
        "scroll",
        "eval",
        "screenshot"
      ]
    });
  };

  socket.onmessage = (event) => {
    handleBridgeMessage(event.data);
  };

  socket.onclose = () => {
    socket = null;
    stopKeepAlive();
    scheduleReconnect();
  };

  socket.onerror = () => {
    if (socket) {
      socket.close();
    }
  };
}

async function handleBridgeMessage(rawMessage) {
  let message;
  try {
    message = JSON.parse(rawMessage);
  } catch (error) {
    sendToBridge({
      type: "error",
      ok: false,
      error: {
        code: "invalid_json",
        message: String(error)
      }
    });
    return;
  }

  if (message.type === "ping" || message.action === "ping") {
    sendToBridge({
      type: "pong",
      id: message.id,
      ts: Date.now()
    });
    return;
  }

  const id = message.id || crypto.randomUUID();
  try {
    const timeoutMs = commandTimeoutMs(message.action, message.payload || {});
    const data = await withTimeout(
      handleCommand(message),
      timeoutMs,
      "command_timeout",
      `Browser action timed out after ${timeoutMs}ms: ${message.action}`
    );
    sendToBridge({
      type: "response",
      id,
      ok: true,
      data
    });
  } catch (error) {
    sendToBridge({
      type: "response",
      id,
      ok: false,
      error: serializeError(error)
    });
  }
}

function serializeError(error) {
  const fallbackMessage = error && error.stack
    ? error.stack
    : (error && error.name ? error.name : String(error));
  return {
    code: error && error.code ? error.code : "command_failed",
    message: error && error.message ? error.message : fallbackMessage,
    retryable: Boolean(error && error.retryable)
  };
}

function commandError(code, message, retryable = false) {
  const error = new Error(message);
  error.code = code;
  error.retryable = retryable;
  return error;
}

async function handleCommand(message) {
  const action = message.action;
  const payload = message.payload || {};

  switch (action) {
    case "status":
      return commandStatus();
    case "tabs":
      return commandTabs();
    case "activate_tab":
      return commandActivateTab(message.tab_id || payload.tab_id);
    case "new_tab":
      return commandNewTab(payload);
    case "navigate":
      return commandNavigate(message.tab_id || payload.tab_id, payload);
    case "snapshot":
      return commandSnapshot(message.tab_id || payload.tab_id, payload);
    case "click":
      return commandClick(message.tab_id || payload.tab_id, payload);
    case "type":
      return commandType(message.tab_id || payload.tab_id, payload);
    case "press":
      return commandPress(message.tab_id || payload.tab_id, payload);
    case "scroll":
      return commandScroll(message.tab_id || payload.tab_id, payload);
    case "eval":
      return commandEval(message.tab_id || payload.tab_id, payload);
    case "screenshot":
      return commandScreenshot(message.tab_id || payload.tab_id, payload);
    default:
      throw commandError("unknown_action", `Unknown browser action: ${action}`);
  }
}

async function commandStatus() {
  const allTabs = await chrome.tabs.query({});
  const activeTab = await getActiveTab();
  return {
    connected: isSocketOpen(),
    bridge_url: BRIDGE_URL,
    protocol_version: PROTOCOL_VERSION,
    extension_id: chrome.runtime.id,
    last_connected_at: lastConnectedAt,
    tab_count: allTabs.length,
    active_tab: activeTab ? tabSummary(activeTab) : null
  };
}

async function commandTabs() {
  const windows = await chrome.windows.getAll({
    populate: true,
    windowTypes: ["normal"]
  });
  return {
    windows: windows.map((windowInfo) => ({
      id: windowInfo.id,
      focused: windowInfo.focused,
      state: windowInfo.state,
      tabs: (windowInfo.tabs || []).map(tabSummary)
    }))
  };
}

async function commandActivateTab(tabId) {
  const resolvedTabId = await resolveTabId(tabId);
  const tab = await chrome.tabs.get(resolvedTabId);
  await chrome.windows.update(tab.windowId, { focused: true });
  const activeTab = await chrome.tabs.update(resolvedTabId, { active: true });
  return {
    tab: tabSummary(activeTab)
  };
}

async function commandNewTab(payload) {
  const tab = await chrome.tabs.create({
    url: normalizeUrl(payload.url || "about:blank"),
    active: payload.active !== false
  });
  return {
    tab: tabSummary(tab)
  };
}

async function commandNavigate(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  const url = normalizeUrl(payload.url);
  const tab = await chrome.tabs.update(resolvedTabId, {
    url,
    active: payload.active !== false
  });
  if (payload.wait_ms) {
    await sleep(Number(payload.wait_ms));
  }
  return {
    tab: tabSummary(tab),
    url
  };
}

async function commandSnapshot(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  await assertControllableTab(resolvedTabId);
  return executePageSnapshots(resolvedTabId, payload);
}

async function commandClick(tabId, payload) {
  if (payload.text && !payload.ref && !payload.selector) {
    throw commandError(
      "text_click_unsupported",
      "Click by text is unsupported. Use snapshot to get a ref or selector first.",
      false
    );
  }
  const resolvedTabId = await resolveTabId(tabId);
  await commandActivateTab(resolvedTabId);
  await assertControllableTab(resolvedTabId);
  const location = await locateTarget(resolvedTabId, payload);
  if (location.frameId !== 0 && location.frameId !== undefined) {
    const clickResult = await executePageHelper(resolvedTabId, "click", {
      ...payload,
      ref: location.localRef || payload.ref,
      focus: true
    }, { frameId: location.frameId });
    if (!clickResult || !clickResult.clicked) {
      throw commandError("frame_click_failed", "Could not click the iframe target.", true);
    }
    return {
      clicked: true,
      target: location.element,
      input_mode: "frame_js_fallback",
      frame_id: location.frameId,
      note: "Iframe target clicked inside its frame with page helper fallback; top-frame human-like mouse path is not used for this target."
    };
  }
  const clickPlan = buildClickPlan(location.element.rect, payload);

  try {
    await withDebugger(resolvedTabId, async (debuggee) => {
      await movePointerLikeHuman(debuggee, clickPlan);
      if (clickPlan.beforeDownDelayMs > 0) {
        await sleep(clickPlan.beforeDownDelayMs);
      }
      await debuggerCommand(debuggee, "Input.dispatchMouseEvent", {
        type: "mousePressed",
        x: clickPlan.target.x,
        y: clickPlan.target.y,
        button: "left",
        clickCount: 1
      });
      await sleep(clickPlan.pressDurationMs);
      await debuggerCommand(debuggee, "Input.dispatchMouseEvent", {
        type: "mouseReleased",
        x: clickPlan.target.x,
        y: clickPlan.target.y,
        button: "left",
        clickCount: 1
      });
      if (clickPlan.afterClickDelayMs > 0) {
        await sleep(clickPlan.afterClickDelayMs);
      }
    });
    lastPointerPosition = { ...clickPlan.target };
  } catch (error) {
    if (!payload.disable_js_fallback && isDebuggerAttachConflict(error)) {
      return clickWithPageHelperFallback(resolvedTabId, payload, location, error);
    }
    throw error;
  }

  return {
    clicked: true,
    target: location.element,
    input_mode: clickPlan.mode,
    click_point: clickPlan.target,
    movement_steps: clickPlan.path.length,
    press_duration_ms: clickPlan.pressDurationMs
  };
}

async function clickWithPageHelperFallback(tabId, payload, location, cause) {
  const clickResult = await executePageHelper(tabId, "click", {
    ...payload,
    ref: location.localRef || payload.ref,
    selector: location.element.selector,
    focus: true
  });
  if (!clickResult || !clickResult.clicked) {
    throw commandError(
      "page_js_click_failed",
      `Debugger click failed and page JS fallback could not click the target: ${errorMessage(cause)}`,
      true
    );
  }
  return {
    clicked: true,
    target: location.element,
    input_mode: "page_js_fallback",
    fallback_reason: errorMessage(cause),
    note: "Chrome debugger was unavailable, so the extension used element.click() as a fallback."
  };
}

async function commandType(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  await commandActivateTab(resolvedTabId);
  await assertControllableTab(resolvedTabId);

  let target = null;
  if (payload.ref || payload.selector || payload.text) {
    const location = await locateTarget(resolvedTabId, payload);
    target = location.element;
    if (location.frameId === 0 || location.frameId === undefined) {
      const clickResult = await commandClick(resolvedTabId, payload);
      target = clickResult.target;
    }
    if (payload.after_click_delay_ms) {
      await sleep(Number(payload.after_click_delay_ms));
    }
  }

  const text = String(payload.text_to_type ?? payload.value ?? "");
  if (!text) {
    throw commandError("empty_text", "type requires payload.text_to_type or payload.value.");
  }

  const typePlan = buildTypePlan(text, payload);
  await withDebugger(resolvedTabId, async (debuggee) => {
    for (const action of typePlan.actions) {
      if (action.kind === "insert") {
        await debuggerCommand(debuggee, "Input.insertText", { text: action.text });
      } else if (action.kind === "backspace") {
        await dispatchKey(debuggee, normalizeKeySpec("Backspace"));
      }
      if (action.delayAfterMs > 0) {
        await sleep(action.delayAfterMs);
      }
    }
  });

  return {
    typed: true,
    characters: Array.from(text).length,
    target,
    input_mode: typePlan.mode,
    input_events: typePlan.actions.length,
    total_delay_ms: typePlan.totalDelayMs
  };
}

async function commandPress(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  await commandActivateTab(resolvedTabId);
  await assertControllableTab(resolvedTabId);

  const keySpec = normalizeKeySpec(payload.key || payload.shortcut);
  await withDebugger(resolvedTabId, async (debuggee) => {
    await dispatchKey(debuggee, keySpec);
  });

  return {
    pressed: true,
    key: keySpec.label
  };
}

async function dispatchKey(debuggee, keySpec) {
  await debuggerCommand(debuggee, "Input.dispatchKeyEvent", {
    type: "keyDown",
    key: keySpec.key,
    code: keySpec.code,
    windowsVirtualKeyCode: keySpec.keyCode,
    nativeVirtualKeyCode: keySpec.keyCode,
    modifiers: keySpec.modifiers
  });
  await sleep(randomInt(25, 90));
  await debuggerCommand(debuggee, "Input.dispatchKeyEvent", {
    type: "keyUp",
    key: keySpec.key,
    code: keySpec.code,
    windowsVirtualKeyCode: keySpec.keyCode,
    nativeVirtualKeyCode: keySpec.keyCode,
    modifiers: keySpec.modifiers
  });
}

async function commandScroll(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  await commandActivateTab(resolvedTabId);
  await assertControllableTab(resolvedTabId);

  if (payload.ref || payload.selector || payload.text) {
    const location = await locateTarget(resolvedTabId, payload);
    const deltaY = Number(payload.delta_y ?? payload.dy ?? payload.pixels ?? 700);
    const deltaX = Number(payload.delta_x ?? payload.dx ?? 0);
    await withDebugger(resolvedTabId, async (debuggee) => {
      await debuggerCommand(debuggee, "Input.dispatchMouseEvent", {
        type: "mouseWheel",
        x: location.element.rect.center_x,
        y: location.element.rect.center_y,
        deltaX,
        deltaY: payload.direction === "up" ? -Math.abs(deltaY) : deltaY
      });
    });
    return {
      scrolled: true,
      mode: "wheel",
      target: location.element
    };
  }

  const result = await executePageHelper(resolvedTabId, "scroll", payload);
  return {
    scrolled: true,
    mode: "window",
    result
  };
}

async function commandEval(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  await assertControllableTab(resolvedTabId);
  const expression = String(payload.expression || "");
  if (!expression.trim()) {
    throw commandError("empty_expression", "eval requires payload.expression.");
  }

  return withDebugger(resolvedTabId, async (debuggee) => {
    const result = await debuggerCommand(debuggee, "Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true
    });
    return {
      result: result.result ? result.result.value : undefined,
      exception: result.exceptionDetails || null
    };
  });
}

async function commandScreenshot(tabId, payload) {
  const resolvedTabId = await resolveTabId(tabId);
  await assertControllableTab(resolvedTabId);
  return withDebugger(resolvedTabId, async (debuggee) => {
    await debuggerCommand(debuggee, "Page.enable", {});
    const result = await debuggerCommand(debuggee, "Page.captureScreenshot", {
      format: payload.format || "png",
      quality: payload.quality,
      fromSurface: payload.from_surface !== false
    });
    return {
      format: payload.format || "png",
      data: result.data
    };
  });
}

async function locateTarget(tabId, payload) {
  const refTarget = parseFrameRef(payload.ref);
  const frameId = payload.frame_id !== undefined
    ? Number(payload.frame_id)
    : refTarget.frameId;
  const location = await executePageHelper(tabId, "locate", {
    ref: payload.ref,
    ...(refTarget.localRef ? { ref: refTarget.localRef } : {}),
    selector: payload.selector,
    text: payload.text,
    exact: payload.exact,
    focus: payload.focus,
    element_strategy: payload.element_strategy
  }, frameId !== undefined ? { frameId } : {});

  if (!location || !location.found) {
    const reason = location && location.reason ? location.reason : "target_not_found";
    const details = location && location.text_search
      ? ` text_search=${JSON.stringify(location.text_search)}`
      : "";
    throw commandError(reason, `Could not find the requested page target.${details}`, true);
  }
  if (location.element.disabled) {
    throw commandError("target_disabled", "The requested page target is disabled.", true);
  }
  const resolvedFrameId = frameId === undefined ? 0 : frameId;
  return {
    ...location,
    frameId: resolvedFrameId,
    localRef: refTarget.localRef || payload.ref,
    element: prefixElementRef(location.element, resolvedFrameId)
  };
}

async function executePageSnapshots(tabId, payload) {
  await withTimeout(
    chrome.scripting.executeScript({
      target: { tabId, allFrames: true },
      files: ["page_helper.js"]
    }),
    CHROME_API_TIMEOUT_MS,
    "scripting_timeout",
    "Timed out injecting page_helper.js for snapshot."
  );

  const results = await withTimeout(
    chrome.scripting.executeScript({
      target: { tabId, allFrames: true },
      func: (helperPayload) => {
        const helper = window.__XAGENT_PAGE_HELPER__;
        if (!helper || typeof helper.snapshot !== "function") {
          throw new Error("XAgent page helper snapshot method not available.");
        }
        return helper.snapshot(helperPayload || {});
      },
      args: [payload || {}]
    }),
    CHROME_API_TIMEOUT_MS,
    "scripting_timeout",
    "Timed out collecting page snapshot."
  );

  if (!results || !results.length) {
    throw commandError("script_no_result", "Page helper returned no frame snapshots.", true);
  }
  return aggregateFrameSnapshots(results);
}

async function executePageHelper(tabId, method, payload, options = {}) {
  const target = options.frameId !== undefined
    ? { tabId, frameIds: [Number(options.frameId)] }
    : { tabId };

  await withTimeout(
    chrome.scripting.executeScript({
      target,
      files: ["page_helper.js"]
    }),
    CHROME_API_TIMEOUT_MS,
    "scripting_timeout",
    `Timed out injecting page_helper.js for ${method}.`
  );

  const results = await withTimeout(
    chrome.scripting.executeScript({
      target,
      func: (helperMethod, helperPayload) => {
        const helper = window.__XAGENT_PAGE_HELPER__;
        if (!helper || typeof helper[helperMethod] !== "function") {
          throw new Error(`XAgent page helper method not available: ${helperMethod}`);
        }
        return helper[helperMethod](helperPayload || {});
      },
      args: [method, payload || {}]
    }),
    CHROME_API_TIMEOUT_MS,
    "scripting_timeout",
    `Timed out executing page helper method: ${method}.`
  );

  if (!results || !results.length) {
    throw commandError("script_no_result", "Page helper returned no result.", true);
  }
  return results[0].result;
}

function aggregateFrameSnapshots(results) {
  const frames = [];
  const allElements = [];
  const sortedResults = [...results].sort((left, right) => Number(left.frameId) - Number(right.frameId));
  let topSnapshot = null;

  for (const item of sortedResults) {
    const frameId = Number(item.frameId || 0);
    const snapshot = item.result || {};
    const isTop = frameId === 0 || (snapshot.frame && snapshot.frame.is_top);
    const frameRef = frameRefFor(frameId);
    const elements = (snapshot.elements || []).map((element) => prefixElementRef(element, frameId));
    allElements.push(...elements);
    frames.push({
      frame_id: frameId,
      frame_ref: frameRef,
      is_top: isTop,
      url: snapshot.url || "",
      title: snapshot.title || "",
      accessible: true,
      element_count: elements.length,
      elements
    });

    if (isTop || !topSnapshot) {
      topSnapshot = snapshot;
    }
  }

  const inaccessibleFrames = (topSnapshot && topSnapshot.iframe_elements ? topSnapshot.iframe_elements : []).map((iframeInfo, index) => ({
    frame_ref: `iframe:${index}`,
    accessible: false,
    url: iframeInfo.src || "",
    title: iframeInfo.title || iframeInfo.name || "",
    selector: iframeInfo.selector,
    rect: iframeInfo.rect,
    note: "This iframe DOM was not returned by chrome.scripting allFrames. It may be restricted, empty, or not loaded yet."
  }));

  return {
    url: topSnapshot ? topSnapshot.url : "",
    title: topSnapshot ? topSnapshot.title : "",
    text: topSnapshot ? topSnapshot.text : "",
    viewport: topSnapshot ? topSnapshot.viewport : null,
    elements: allElements,
    frames,
    inaccessible_iframes: inaccessibleFrames,
    truncated_elements: sortedResults.some((item) => item.result && item.result.truncated_elements)
  };
}

function parseFrameRef(ref) {
  if (!ref || typeof ref !== "string") {
    return {};
  }
  const match = /^f(\d+):(e\d+)$/.exec(ref);
  if (!match) {
    return {};
  }
  return {
    frameId: Number(match[1]),
    localRef: match[2]
  };
}

function frameRefFor(frameId) {
  return frameId === 0 ? "top" : `f${frameId}`;
}

function prefixElementRef(element, frameId) {
  if (!element || typeof element !== "object") {
    return element;
  }
  const localRef = element.ref;
  return {
    ...element,
    ref: frameId === 0 || !localRef ? localRef : `f${frameId}:${localRef}`,
    local_ref: localRef,
    frame_id: frameId,
    frame_ref: frameRefFor(frameId)
  };
}

async function resolveTabId(tabId) {
  if (tabId !== undefined && tabId !== null) {
    return Number(tabId);
  }
  const activeTab = await getActiveTab();
  if (!activeTab) {
    throw commandError("no_tab", "No browser tab is available.", true);
  }
  return activeTab.id;
}

async function getActiveTab() {
  const currentWindowTabs = await chrome.tabs.query({
    active: true,
    currentWindow: true
  });
  if (currentWindowTabs.length) {
    return currentWindowTabs[0];
  }

  const allActiveTabs = await chrome.tabs.query({ active: true });
  if (allActiveTabs.length) {
    return allActiveTabs[0];
  }

  const allTabs = await chrome.tabs.query({});
  return allTabs[0] || null;
}

async function assertControllableTab(tabId) {
  const tab = await chrome.tabs.get(tabId);
  const url = tab.url || "";
  const blockedPrefixes = [
    "chrome://",
    "chrome-extension://",
    "devtools://",
    "edge://",
    "about:"
  ];
  if (blockedPrefixes.some((prefix) => url.startsWith(prefix))) {
    throw commandError("unsupported_url", `Cannot control this Chrome internal page: ${url}`);
  }
  return tab;
}

function tabSummary(tab) {
  return {
    id: tab.id,
    window_id: tab.windowId,
    index: tab.index,
    active: tab.active,
    highlighted: tab.highlighted,
    title: tab.title || "",
    url: tab.url || "",
    status: tab.status,
    pinned: tab.pinned,
    audible: tab.audible
  };
}

function normalizeUrl(url) {
  if (!url) {
    throw commandError("missing_url", "A URL is required.");
  }
  const value = String(url).trim();
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(value)) {
    return value;
  }
  return `https://${value}`;
}

async function withDebugger(tabId, callback) {
  const debuggee = { tabId };
  await safeDetachDebugger(debuggee);
  await attachDebugger(debuggee);
  try {
    return await callback(debuggee);
  } finally {
    await safeDetachDebugger(debuggee);
  }
}

function attachDebugger(debuggee) {
  return debuggerCallback(
    (done) => chrome.debugger.attach(debuggee, DEBUGGER_PROTOCOL_VERSION, done),
    DEBUGGER_API_TIMEOUT_MS,
    "debugger_attach_timeout",
    "Timed out attaching Chrome debugger.",
    "debugger_attach_failed"
  );
}

function detachDebugger(debuggee) {
  return debuggerCallback(
    (done) => chrome.debugger.detach(debuggee, done),
    DEBUGGER_API_TIMEOUT_MS,
    "debugger_detach_timeout",
    "Timed out detaching Chrome debugger.",
    "debugger_detach_failed"
  );
}

function debuggerCommand(debuggee, method, params) {
  return debuggerCallback(
    (done) => chrome.debugger.sendCommand(debuggee, method, params || {}, done),
    DEBUGGER_API_TIMEOUT_MS,
    "debugger_command_timeout",
    `Timed out sending Chrome debugger command: ${method}`,
    "debugger_command_failed"
  );
}

function debuggerCallback(start, timeoutMs, timeoutCode, timeoutMessage, errorCode) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) {
        return;
      }
      settled = true;
      reject(commandError(timeoutCode, timeoutMessage, true));
    }, timeoutMs);

    const finish = (result) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      const error = chrome.runtime.lastError;
      if (error) {
        reject(commandError(errorCode, error.message, true));
        return;
      }
      resolve(result || {});
    };

    try {
      start(finish);
    } catch (error) {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(error);
      }
    }
  });
}

async function safeDetachDebugger(debuggee) {
  try {
    await detachDebugger(debuggee);
  } catch (error) {
    if (!isDebuggerNotAttached(error)) {
      console.warn("Failed to detach debugger", error);
    }
  }
}

function isDebuggerAttachConflict(error) {
  return error &&
    error.code === "debugger_attach_failed" &&
    /debugger|attached/i.test(errorMessage(error));
}

function isDebuggerNotAttached(error) {
  return /not attached|not debugging|no tab with given id/i.test(errorMessage(error));
}

function errorMessage(error) {
  if (!error) {
    return "";
  }
  return error.message || error.stack || error.name || String(error);
}

async function movePointerLikeHuman(debuggee, plan) {
  for (const point of plan.path) {
    await debuggerCommand(debuggee, "Input.dispatchMouseEvent", {
      type: "mouseMoved",
      x: point.x,
      y: point.y,
      button: "none"
    });
    if (point.delayAfterMs > 0) {
      await sleep(point.delayAfterMs);
    }
  }
}

function buildClickPlan(rect, payload = {}) {
  const mode = payload.mode || payload.input_mode || "human_like";
  const target = pickClickPoint(rect, payload);
  if (mode === "fast") {
    return {
      mode,
      target,
      path: [{ ...target, delayAfterMs: 0 }],
      beforeDownDelayMs: 0,
      pressDurationMs: 35,
      afterClickDelayMs: Number(payload.after_click_delay_ms || 0)
    };
  }

  const start = resolvePointerStart(payload);
  const distance = Math.hypot(target.x - start.x, target.y - start.y);
  const requestedSteps = Number(payload.move_steps || 0);
  const steps = clamp(
    requestedSteps || Math.round(distance / 32) + randomInt(8, 18),
    8,
    64
  );
  const durationMs = clamp(
    Number(payload.move_duration_ms || 0) || Math.round(distance * randomFloat(0.45, 0.95)) + randomInt(120, 360),
    160,
    1400
  );
  const path = buildPointerPath(start, target, steps, durationMs);

  return {
    mode,
    target,
    path,
    beforeDownDelayMs: Number(payload.before_down_delay_ms || randomInt(45, 180)),
    pressDurationMs: Number(payload.press_duration_ms || randomInt(45, 135)),
    afterClickDelayMs: Number(payload.after_click_delay_ms || randomInt(80, 240))
  };
}

function pickClickPoint(rect, payload = {}) {
  if (payload.x !== undefined && payload.y !== undefined) {
    return {
      x: Number(payload.x),
      y: Number(payload.y)
    };
  }

  const width = Math.max(1, Number(rect.width || 1));
  const height = Math.max(1, Number(rect.height || 1));
  const centerX = Number(rect.center_x);
  const centerY = Number(rect.center_y);
  const jitterScale = payload.jitter_scale === undefined ? 0.22 : Number(payload.jitter_scale);
  const maxJitterX = Math.min(width * jitterScale, Math.max(3, width / 2 - 3));
  const maxJitterY = Math.min(height * jitterScale, Math.max(3, height / 2 - 3));

  return {
    x: Math.round(centerX + randomFloat(-maxJitterX, maxJitterX)),
    y: Math.round(centerY + randomFloat(-maxJitterY, maxJitterY))
  };
}

function resolvePointerStart(payload = {}) {
  if (payload.start_x !== undefined && payload.start_y !== undefined) {
    return {
      x: Number(payload.start_x),
      y: Number(payload.start_y)
    };
  }
  return { ...lastPointerPosition };
}

function buildPointerPath(start, target, steps, durationMs) {
  const path = [];
  const control1 = {
    x: start.x + (target.x - start.x) * randomFloat(0.22, 0.42) + randomFloat(-80, 80),
    y: start.y + (target.y - start.y) * randomFloat(0.12, 0.35) + randomFloat(-60, 60)
  };
  const control2 = {
    x: start.x + (target.x - start.x) * randomFloat(0.58, 0.85) + randomFloat(-70, 70),
    y: start.y + (target.y - start.y) * randomFloat(0.62, 0.9) + randomFloat(-60, 60)
  };

  let allocatedDelay = 0;
  for (let index = 1; index <= steps; index += 1) {
    const t = index / steps;
    const eased = easeInOutCubic(t);
    const point = cubicBezier(start, control1, control2, target, eased);
    const wobble = Math.sin(t * Math.PI) * randomFloat(-1.6, 1.6);
    const delay = index === steps
      ? Math.max(0, durationMs - allocatedDelay)
      : randomInt(4, Math.max(5, Math.round(durationMs / steps * 1.8)));
    allocatedDelay += delay;
    path.push({
      x: Math.round(point.x + wobble),
      y: Math.round(point.y - wobble),
      delayAfterMs: delay
    });
  }

  path[path.length - 1] = {
    x: Math.round(target.x),
    y: Math.round(target.y),
    delayAfterMs: path[path.length - 1].delayAfterMs
  };
  return path;
}

function buildTypePlan(text, payload = {}) {
  const mode = payload.mode || payload.input_mode || "human_like";
  if (mode === "fast") {
    return {
      mode,
      actions: [{
        kind: "insert",
        text,
        delayAfterMs: Number(payload.delay_after_ms || 0)
      }],
      totalDelayMs: Number(payload.delay_after_ms || 0)
    };
  }

  const actions = [];
  const chars = Array.from(text);
  const minDelay = Number(payload.min_char_delay_ms || 45);
  const maxDelay = Number(payload.max_char_delay_ms || 165);
  const typoRate = clamp(Number(payload.typo_rate ?? 0), 0, 0.18);
  let totalDelayMs = 0;

  chars.forEach((char, index) => {
    if (typoRate > 0 && isTypableChar(char) && Math.random() < typoRate) {
      const typoChar = nearbyTypoChar(char);
      const typoDelay = charDelay(typoChar, minDelay, maxDelay, index);
      actions.push({
        kind: "insert",
        text: typoChar,
        delayAfterMs: typoDelay
      });
      totalDelayMs += typoDelay;

      const backspaceDelay = randomInt(80, 260);
      actions.push({
        kind: "backspace",
        delayAfterMs: backspaceDelay
      });
      totalDelayMs += backspaceDelay;
    }

    const delay = charDelay(char, minDelay, maxDelay, index);
    actions.push({
      kind: "insert",
      text: char,
      delayAfterMs: delay
    });
    totalDelayMs += delay;
  });

  return {
    mode,
    actions,
    totalDelayMs
  };
}

function charDelay(char, minDelay, maxDelay, index) {
  let delay = randomInt(minDelay, maxDelay);
  if (/\s/.test(char)) {
    delay += randomInt(15, 90);
  }
  if (/[,.!?;:]/.test(char)) {
    delay += randomInt(80, 240);
  }
  if (index > 0 && index % randomInt(7, 13) === 0) {
    delay += randomInt(120, 420);
  }
  return delay;
}

function isTypableChar(char) {
  return /^[a-zA-Z0-9]$/.test(char);
}

function nearbyTypoChar(char) {
  const lower = char.toLowerCase();
  const neighbors = {
    a: "sqwz",
    b: "vghn",
    c: "xdfv",
    d: "serfcx",
    e: "wsdr",
    f: "drtgcv",
    g: "ftyhbv",
    h: "gyujnb",
    i: "ujko",
    j: "huikmn",
    k: "jiolm",
    l: "kop",
    m: "njk",
    n: "bhjm",
    o: "iklp",
    p: "ol",
    q: "wa",
    r: "edft",
    s: "awedxz",
    t: "rfgy",
    u: "yhji",
    v: "cfgb",
    w: "qase",
    x: "zsdc",
    y: "tghu",
    z: "asx",
    "0": "9",
    "1": "2",
    "2": "13",
    "3": "24",
    "4": "35",
    "5": "46",
    "6": "57",
    "7": "68",
    "8": "79",
    "9": "80"
  };
  const options = neighbors[lower] || "abcdefghijklmnopqrstuvwxyz";
  const replacement = options[randomInt(0, options.length - 1)];
  return char === lower ? replacement : replacement.toUpperCase();
}

function cubicBezier(p0, p1, p2, p3, t) {
  const oneMinusT = 1 - t;
  const a = oneMinusT * oneMinusT * oneMinusT;
  const b = 3 * oneMinusT * oneMinusT * t;
  const c = 3 * oneMinusT * t * t;
  const d = t * t * t;
  return {
    x: a * p0.x + b * p1.x + c * p2.x + d * p3.x,
    y: a * p0.y + b * p1.y + c * p2.y + d * p3.y
  };
}

function easeInOutCubic(t) {
  return t < 0.5
    ? 4 * t * t * t
    : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function randomFloat(min, max) {
  return min + Math.random() * (max - min);
}

function randomInt(min, max) {
  const low = Math.ceil(min);
  const high = Math.floor(max);
  return Math.floor(Math.random() * (high - low + 1)) + low;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function normalizeKeySpec(input) {
  const raw = String(input || "").trim();
  if (!raw) {
    throw commandError("missing_key", "press requires payload.key or payload.shortcut.");
  }

  const lower = raw.toLowerCase();
  if (lower === "ctrl+l" || lower === "control+l") {
    return {
      label: "Ctrl+L",
      key: "l",
      code: "KeyL",
      keyCode: 76,
      modifiers: 2
    };
  }

  const map = {
    enter: ["Enter", "Enter", 13],
    tab: ["Tab", "Tab", 9],
    escape: ["Escape", "Escape", 27],
    esc: ["Escape", "Escape", 27],
    backspace: ["Backspace", "Backspace", 8],
    delete: ["Delete", "Delete", 46],
    arrowup: ["ArrowUp", "ArrowUp", 38],
    up: ["ArrowUp", "ArrowUp", 38],
    arrowdown: ["ArrowDown", "ArrowDown", 40],
    down: ["ArrowDown", "ArrowDown", 40],
    arrowleft: ["ArrowLeft", "ArrowLeft", 37],
    left: ["ArrowLeft", "ArrowLeft", 37],
    arrowright: ["ArrowRight", "ArrowRight", 39],
    right: ["ArrowRight", "ArrowRight", 39],
    home: ["Home", "Home", 36],
    end: ["End", "End", 35],
    pageup: ["PageUp", "PageUp", 33],
    pagedown: ["PageDown", "PageDown", 34]
  };

  const mapped = map[lower];
  if (mapped) {
    return {
      label: mapped[0],
      key: mapped[0],
      code: mapped[1],
      keyCode: mapped[2],
      modifiers: 0
    };
  }

  if (/^[a-z]$/i.test(raw)) {
    const upper = raw.toUpperCase();
    return {
      label: raw,
      key: raw,
      code: `Key${upper}`,
      keyCode: upper.charCodeAt(0),
      modifiers: 0
    };
  }

  throw commandError("unsupported_key", `Unsupported key: ${raw}`);
}

chrome.runtime.onInstalled.addListener(() => {
  connectBridge();
});

chrome.runtime.onStartup.addListener(() => {
  connectBridge();
});

chrome.runtime.onMessage.addListener((_message, _sender, sendResponse) => {
  connectBridge();
  sendResponse({ ok: true, connected: isSocketOpen() });
  return false;
});

chrome.action.onClicked.addListener(() => {
  connectBridge();
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === RECONNECT_ALARM_NAME) {
    reconnectAlarmScheduled = false;
    connectBridge();
  }
});

connectBridge();
