(function () {
  const HELPER_KEY = "__XAGENT_PAGE_HELPER__";

  function cssEscape(value) {
    if (window.CSS && typeof window.CSS.escape === "function") {
      return window.CSS.escape(String(value));
    }
    return String(value).replace(/[^a-zA-Z0-9_-]/g, "\\$&");
  }

  function normalizeText(value, maxLength = 300) {
    const text = String(value || "").replace(/\s+/g, " ").trim();
    if (text.length <= maxLength) {
      return text;
    }
    return `${text.slice(0, maxLength)}...`;
  }

  function isVisible(element) {
    if (!element || element.nodeType !== Node.ELEMENT_NODE) {
      return false;
    }
    const rect = element.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return false;
    }
    const style = window.getComputedStyle(element);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      Number(style.opacity) === 0
    ) {
      return false;
    }
    return rect.bottom >= 0 &&
      rect.right >= 0 &&
      rect.top <= window.innerHeight &&
      rect.left <= window.innerWidth;
  }

  function inferRole(element) {
    const explicit = element.getAttribute("role");
    if (explicit) {
      return explicit;
    }

    const tag = element.tagName.toLowerCase();
    if (tag === "a" && element.hasAttribute("href")) return "link";
    if (tag === "button") return "button";
    if (tag === "textarea") return "textbox";
    if (tag === "select") return "combobox";
    if (tag === "summary") return "button";
    if (tag === "input") {
      const type = (element.getAttribute("type") || "text").toLowerCase();
      if (["button", "submit", "reset"].includes(type)) return "button";
      if (type === "checkbox") return "checkbox";
      if (type === "radio") return "radio";
      if (type === "range") return "slider";
      return "textbox";
    }
    if (element.isContentEditable) return "textbox";
    return tag;
  }

  function elementText(element, maxLength = 1000) {
    const tag = element.tagName.toLowerCase();
    const aria = element.getAttribute("aria-label");
    const title = element.getAttribute("title");
    const placeholder = element.getAttribute("placeholder");
    const alt = element.getAttribute("alt");
    const value = tag === "input" || tag === "textarea" || tag === "select"
      ? element.value
      : "";

    return normalizeText(
      aria || title || placeholder || alt || value || element.innerText || element.textContent || "",
      maxLength
    );
  }

  function nthOfType(element) {
    let index = 1;
    let sibling = element.previousElementSibling;
    while (sibling) {
      if (sibling.tagName === element.tagName) {
        index += 1;
      }
      sibling = sibling.previousElementSibling;
    }
    return index;
  }

  function selectorFor(element) {
    if (element.id) {
      return `#${cssEscape(element.id)}`;
    }

    const parts = [];
    let current = element;
    while (current && current.nodeType === Node.ELEMENT_NODE && current !== document.body) {
      const tag = current.tagName.toLowerCase();
      let part = tag;
      const classList = Array.from(current.classList || []).slice(0, 2);
      if (classList.length > 0) {
        part += classList.map((name) => `.${cssEscape(name)}`).join("");
      }
      part += `:nth-of-type(${nthOfType(current)})`;
      parts.unshift(part);
      current = current.parentElement;
      if (parts.length >= 5) {
        break;
      }
    }

    return parts.length ? parts.join(" > ") : element.tagName.toLowerCase();
  }

  function rectInfo(element) {
    const rect = element.getBoundingClientRect();
    return {
      x: Math.round(rect.x),
      y: Math.round(rect.y),
      width: Math.round(rect.width),
      height: Math.round(rect.height),
      center_x: Math.round(rect.left + rect.width / 2),
      center_y: Math.round(rect.top + rect.height / 2)
    };
  }

  function disabledState(element) {
    return Boolean(
      element.disabled ||
      element.getAttribute("aria-disabled") === "true" ||
      element.closest("[aria-disabled='true']")
    );
  }

  const INTERACTIVE_ATTR_PATTERN = /(?:btn|button|click|action|submit|confirm|cancel|close|ok|next|prev|buy|cart|sku|option|select|selected|coupon|purchase|order|pay|收藏|购买|购物车|领券|立即|加入|规格|颜色|分类|数量|提交|确定|取消|关闭|下一步|支付)/i;
  const ALL_SCAN_EXCLUDED_TAGS = new Set([
    "html",
    "head",
    "script",
    "style",
    "meta",
    "link",
    "noscript",
    "template"
  ]);

  function allBodyElements(maxScanElements = 5000) {
    if (!document.body) {
      return [];
    }
    return Array.from(document.body.querySelectorAll("*"))
      .filter((element) => !ALL_SCAN_EXCLUDED_TAGS.has(element.tagName.toLowerCase()))
      .slice(0, maxScanElements);
  }

  function nativeInteractiveCandidates() {
    const selector = [
      "a[href]",
      "button",
      "input",
      "textarea",
      "select",
      "summary",
      "[contenteditable='']",
      "[contenteditable='true']",
      "[role]",
      "[tabindex]:not([tabindex='-1'])"
    ].join(",");
    return Array.from(document.querySelectorAll(selector));
  }

  function attributeText(element) {
    const parts = [];
    const directAttributes = [
      "id",
      "class",
      "role",
      "type",
      "name",
      "title",
      "aria-label",
      "data-action",
      "data-role",
      "data-type",
      "data-spm-click"
    ];
    for (const name of directAttributes) {
      const value = element.getAttribute(name);
      if (value) {
        parts.push(`${name}=${value}`);
      }
    }
    for (const attr of Array.from(element.attributes || [])) {
      if (attr.name.startsWith("data-") || attr.name.startsWith("aria-")) {
        parts.push(`${attr.name}=${attr.value}`);
      }
    }
    return parts.join(" ");
  }

  function hasPointerCursor(element) {
    try {
      return window.getComputedStyle(element).cursor === "pointer";
    } catch (_) {
      return false;
    }
  }

  function hasInlineClickHandler(element) {
    return element.hasAttribute("onclick") || typeof element.onclick === "function";
  }

  function hasInteractiveAttributes(element) {
    return INTERACTIVE_ATTR_PATTERN.test(attributeText(element));
  }

  function isNativeInteractiveElement(element) {
    const tag = element.tagName.toLowerCase();
    if (["button", "input", "textarea", "select", "summary"].includes(tag)) {
      return true;
    }
    return tag === "a" && element.hasAttribute("href");
  }

  function isLikelyInteractive(element) {
    return hasInlineClickHandler(element) ||
      hasPointerCursor(element) ||
      hasInteractiveAttributes(element);
  }

  function dedupeElements(elements) {
    return Array.from(new Set(elements));
  }

  function interactiveCandidates(options = {}) {
    const strategy = options.element_strategy || options.elementStrategy || "interactive";
    const maxScanElements = Number(options.max_scan_elements || 5000);
    const allElements = allBodyElements(maxScanElements);
    if (strategy === "all") {
      return allElements;
    }

    const nativeCandidates = nativeInteractiveCandidates();
    const heuristicCandidates = allElements.filter(isLikelyInteractive);
    return dedupeElements([...nativeCandidates, ...heuristicCandidates]);
  }

  function compactAttributes(element) {
    const attrs = {};
    const names = [
      "id",
      "class",
      "name",
      "type",
      "role",
      "title",
      "aria-label",
      "placeholder",
      "href"
    ];
    for (const name of names) {
      const value = element.getAttribute(name);
      if (value) {
        attrs[name === "class" ? "class_name" : name.replace("-", "_")] = normalizeText(value, 300);
      }
    }
    for (const attr of Array.from(element.attributes || [])) {
      if ((attr.name.startsWith("data-") || attr.name.startsWith("aria-")) && attrs[attr.name] === undefined) {
        attrs[attr.name] = normalizeText(attr.value, 160);
      }
    }
    return attrs;
  }

  function elementSignals(element) {
    return {
      native: isNativeInteractiveElement(element),
      onclick: hasInlineClickHandler(element),
      pointer: hasPointerCursor(element),
      attr_keyword: hasInteractiveAttributes(element)
    };
  }

  function makeElementRecord(element, ref) {
    return {
      ref,
      tag: element.tagName.toLowerCase(),
      role: inferRole(element),
      text: elementText(element),
      selector: selectorFor(element),
      rect: rectInfo(element),
      attrs: compactAttributes(element),
      signals: elementSignals(element),
      visible: isVisible(element),
      disabled: disabledState(element)
    };
  }

  function buildSnapshot(options = {}) {
    const rawTextChars = Number(options.raw_text_chars || options.max_raw_text_chars || 30000);
    const rawElementLimit = Number(options.raw_element_limit || options.max_raw_elements || 2500);
    const candidates = interactiveCandidates(options);
    const elements = [];
    const refMap = {};
    let visibleElementCount = 0;

    for (const element of candidates) {
      if (!isVisible(element)) {
        continue;
      }
      visibleElementCount += 1;
      if (elements.length >= rawElementLimit) {
        continue;
      }
      const ref = `e${visibleElementCount}`;
      const record = makeElementRecord(element, ref);
      elements.push(record);
      refMap[ref] = record.selector;
    }

    window.__XAGENT_ELEMENT_REFS__ = refMap;

    const visibleText = normalizeText(document.body ? document.body.innerText : "", rawTextChars);
    return {
      url: location.href,
      title: document.title,
      frame: frameInfo(),
      text: visibleText,
      viewport: {
        width: window.innerWidth,
        height: window.innerHeight,
        scroll_x: Math.round(window.scrollX),
        scroll_y: Math.round(window.scrollY)
      },
      elements,
      iframe_elements: window.top === window ? iframeElements() : [],
      element_strategy: options.element_strategy || options.elementStrategy || "interactive",
      raw_element_count: visibleElementCount,
      raw_element_limit: rawElementLimit,
      truncated_elements: visibleElementCount > elements.length
    };
  }

  function frameInfo() {
    return {
      is_top: window.top === window,
      url: location.href,
      title: document.title
    };
  }

  function iframeElements() {
    return Array.from(document.querySelectorAll("iframe, frame"))
      .filter(isVisible)
      .map((element, index) => ({
        index,
        tag: element.tagName.toLowerCase(),
        name: element.getAttribute("name") || "",
        title: element.getAttribute("title") || "",
        src: element.getAttribute("src") || "",
        selector: selectorFor(element),
        rect: rectInfo(element),
        visible: true
      }));
  }

  function findByText(text, exact, options = {}) {
    const needle = normalizeText(text).toLowerCase();
    if (!needle) {
      return null;
    }
    const findInCandidates = (candidates) => candidates.find((element) => {
      const candidateText = elementText(element).toLowerCase();
      return exact ? candidateText === needle : candidateText.includes(needle);
    }) || null;

    const primary = interactiveCandidates(options).filter(isVisible);
    const found = findInCandidates(primary);
    if (found || options.element_strategy === "all" || options.elementStrategy === "all") {
      return found;
    }

    return findInCandidates(interactiveCandidates({
      ...options,
      element_strategy: "all"
    }).filter(isVisible));
  }

  function locate(target = {}) {
    let element = null;

    if (target.ref && window.__XAGENT_ELEMENT_REFS__) {
      const selector = window.__XAGENT_ELEMENT_REFS__[target.ref];
      if (selector) {
        element = document.querySelector(selector);
      }
    }

    if (!element && target.selector) {
      element = document.querySelector(target.selector);
    }

    if (!element && target.text) {
      element = findByText(target.text, Boolean(target.exact), target);
    }

    if (!element || !isVisible(element)) {
      return {
        found: false,
        reason: "target_not_found"
      };
    }

    element.scrollIntoView({
      block: "center",
      inline: "center",
      behavior: "auto"
    });

    if (target.focus !== false && typeof element.focus === "function") {
      element.focus({ preventScroll: true });
    }

    return {
      found: true,
      element: makeElementRecord(element, target.ref || null)
    };
  }

  function click(target = {}) {
    const location = locate(target);
    if (!location.found) {
      return location;
    }
    const element = target.selector
      ? document.querySelector(target.selector)
      : document.querySelector(location.element.selector);
    if (!element) {
      return {
        found: false,
        reason: "target_not_found_after_locate"
      };
    }
    element.click();
    return {
      clicked: true,
      element: location.element
    };
  }

  function scrollPage(payload = {}) {
    const direction = payload.direction || "down";
    const pixels = Number(payload.pixels || 700);
    const dx = Number(payload.dx || 0);
    let dy = Number(payload.dy || 0);
    if (!dy) {
      dy = direction === "up" ? -pixels : pixels;
    }
    window.scrollBy({
      left: dx,
      top: dy,
      behavior: payload.smooth ? "smooth" : "auto"
    });
    return {
      scroll_x: Math.round(window.scrollX),
      scroll_y: Math.round(window.scrollY),
      viewport_width: window.innerWidth,
      viewport_height: window.innerHeight
    };
  }

  window[HELPER_KEY] = {
    snapshot: buildSnapshot,
    locate,
    click,
    scroll: scrollPage
  };
})();
