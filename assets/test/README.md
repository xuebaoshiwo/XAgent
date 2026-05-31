# Browser Extension E2E Test

This folder contains a local test page and a small WebSocket bridge used to test the Chrome extension in `assets/browser_extension`.

## Run

```powershell
python assets\test\extension_bridge_test.py
```

The script starts:

- WebSocket bridge: `ws://127.0.0.1:8765/browser`
- HTTP test page: `http://127.0.0.1:8766/test_page.html`

Then it waits for the extension to connect and sends:

1. `status`
2. `tabs`
3. `new_tab`
4. `snapshot`
5. `type`
6. `click`
7. `eval`
8. `scroll`
9. `screenshot`

If no extension connects, reload the unpacked extension in `chrome://extensions/` and run the script again.

If `snapshot` fails with `Could not load file: 'page_helper.js'`, remove the old unpacked extension and load this exact folder again:

```text
E:\XAgent\assets\browser_extension
```

After iframe support changes, the extension `hello` message should report `protocol_version: "0.1.2"`. If it reports an older version, reload the extension in `chrome://extensions/`.
