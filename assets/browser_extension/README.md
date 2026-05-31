# XAgent Daily Browser Bridge

This is an unpacked Chrome extension for controlling your daily Chrome profile from XAgent through a local WebSocket bridge.

It does not start Chrome with `--remote-debugging-port`, does not use Playwright, and does not create a separate browser profile. It runs inside the Chrome profile where you install it, so your normal cookies, login sessions, and extensions are available.

## Permissions

- `debugger`: sends Chrome DevTools Protocol commands to real tabs for input, screenshots, DOM/runtime access, and navigation support.
- `tabs` and `windows`: lists, activates, creates, and navigates tabs.
- `scripting`: injects `page_helper.js` to collect page snapshots and locate elements.
- `storage`: reserved for pairing/session state in the later bridge implementation.
- `alarms`: wakes the service worker so it can reconnect when the local bridge starts later.
- `<all_urls>`: allows the helper to run on ordinary websites you choose to control.

Chrome may show a warning while the extension is attached to a tab for debugging. The service worker attaches only for the duration of a command and detaches afterwards.

## Import Into Daily Chrome

1. Open your normal Chrome.
2. Go to `chrome://extensions/`.
3. Enable `Developer mode`.
4. Click `Load unpacked`.
5. Select this folder:

   ```text
   E:\XAgent\assets\browser_extension
   ```

6. Keep the extension enabled.

After installation, it will try to connect to:

```text
ws://127.0.0.1:8765/browser
```

If the local bridge is not running yet, the extension will keep reconnecting with backoff.

## Bridge Message Shape

Incoming command:

```json
{
  "id": "request-1",
  "action": "snapshot",
  "tab_id": 123,
  "payload": {}
}
```

Successful response:

```json
{
  "type": "response",
  "id": "request-1",
  "ok": true,
  "data": {}
}
```

Failed response:

```json
{
  "type": "response",
  "id": "request-1",
  "ok": false,
  "error": {
    "code": "target_not_found",
    "message": "Could not find the requested page target.",
    "retryable": true
  }
}
```

## Supported Commands

- `status`
- `tabs`
- `activate_tab`
- `new_tab`
- `navigate`
- `snapshot`
- `click`
- `type`
- `press`
- `scroll`
- `eval`
- `screenshot`

Examples:

```json
{"id":"1","action":"tabs","payload":{}}
{"id":"2","action":"snapshot","payload":{"max_elements":80}}
{"id":"3","action":"click","payload":{"ref":"e1"}}
{"id":"4","action":"type","payload":{"ref":"e2","text_to_type":"hello"}}
{"id":"5","action":"press","payload":{"key":"Enter"}}
```

## Notes

- Chrome internal pages such as `chrome://extensions` cannot be controlled.
- Element refs like `e1` come from the latest `snapshot` and should be refreshed after navigation or large DOM changes.
- `eval` is read-only by default and rejects obvious mutating expressions unless `payload.allow_mutation` is true.
