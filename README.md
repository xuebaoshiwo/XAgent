# XAgent

一个基于大语言模型的本地 Agent 框架，能够操控本机文件系统、执行代码、并通过浏览器扩展控制日常 Chrome 会话。

---

## 项目简介

XAgent 是一个 LLM Agent，核心设计目标是**让模型能够直接操控用户计算机**，完成文件操作、代码执行、浏览器控制等任务。它不依赖外部沙箱，所有工具都在本地运行。

### 核心能力

| 能力 | 说明 |
|------|------|
| **文件系统操作** | 读取、写入、补丁修改本地文件 |
| **代码执行** | 运行 Python / JavaScript 代码并获取输出 |
| **用户交互** | 危险操作前主动请求用户确认 |
| **浏览器控制** | 通过 Chrome 扩展操控日常浏览器（非独立实例） |

---

## 项目结构

```text
XAgent/
├── main.py                      # 入口脚本，解析参数并启动 Agent
├── config_sample.yaml           # 模型配置模板（复制为 config.yaml 后填写 API Key）
├── README.md                    # 本文件
│
├── src/                         # 核心源码
│   ├── XAgent.py               # Agent 主类：外层循环（交互）+ 内层循环（推理-执行）
│   ├── message/
│   │   ├── MessageHandeler.py  # 用户消息 / LLM 消息格式化与流式解析
│   │   └── __init__.py
│   ├── model/
│   │   └── ModelClient.py      # 统一封装 OpenAI / Anthropic 协议的多模型客户端
│   ├── prompts/
│   │   └── PromptLoader.py     # 系统提示词加载器（role + constitution + meta）
│   └── tools/
│       ├── Tool.py             # 工具基类
│       ├── GeneralTool.py      # 通用工具实现（file_read / file_write / file_patch / ask_user / code_run）
│       └── ToolManager.py      # 工具注册、Prompt 生成与执行调度
│
├── memory/                      # 记忆与元信息
│   ├── meta/
│   │   ├── role.md             # Agent 角色定义
│   │   └── constitution.md     # 宪法规则（最高优先级行为约束）
│   ├── longterm/               # 长期记忆存储
│   │   └── L1_index.json
│   └── working/                # 工作记忆/临时数据
│
└── browser_extension/           # Chrome 扩展（ unpacked 形式）
    ├── manifest.json           # 扩展清单
    ├── service_worker.js       # Service Worker：WebSocket 连接 + CDP 命令转发
    ├── page_helper.js          # 内容脚本：页面快照、元素定位
    └── README.md               # 扩展使用说明
```

---

## 快速开始

### 1. 环境准备

需要 Python 3.9+，并安装依赖：

```bash
pip install anthropic openai pyyaml
```

### 2. 配置模型

复制 `config_sample.yaml` 为 `config.yaml`，然后添加你的 API Key：

```bash
cp config_sample.yaml config.yaml
```

编辑 `config.yaml`：

```yaml
default_model: kimi_code_plan

models:
  kimi_code_plan:
    provider: kimi
    protocol: anthropic
    api_key: sk-xxxxxxxxxxxxxxxx
    base_url: https://api.kimi.com/coding/
    model_name: kimi-for-coding
    max_tokens: 64000
```

支持 `openai` 和 `anthropic` 两种协议。

### 3. 运行

```bash
# 交互模式
python main.py

# 指定模型
python main.py --model minimax

# 指定代码执行根目录
python main.py --code-root E:\\projects

# 开启详细输出（打印工具调用和结果）
python main.py --verbose
```

---

## 工具说明

### 文件操作

| 工具 | 功能 | 安全提示 |
|------|------|----------|
| `file_read` | 读取本地文件，支持指定行范围和字符上限 | — |
| `file_write` | 写入/覆盖文件 | ⚠️ 危险操作，会覆盖已有文件 |
| `file_patch` | 基于精确字符串匹配的补丁修改 | 优先推荐，避免误覆盖 |

### 代码执行

| 工具 | 功能 |
|------|------|
| `code_run` | 在指定目录下运行 Python 或 JavaScript 代码，返回 stdout / stderr / exit_code |

### 用户交互

| 工具 | 功能 |
|------|------|
| `ask_user` | 危险操作、信息缺失或需要选择时，向用户发起确认请求 |

---

## 浏览器扩展

XAgent 附带一个 Chrome 扩展，用于**控制用户的日常 Chrome 会话**（而非启动独立浏览器实例）。

### 特点

- 不依赖 `--remote-debugging-port`
- 不使用 Playwright
- 复用用户已有登录态、Cookie、扩展
- 通过 `debugger` 权限发送 Chrome DevTools Protocol 命令

### 安装方法

1. 打开 Chrome，进入 `chrome://extensions/`
2. 开启右上角 **开发者模式**
3. 点击 **加载已解压的扩展程序**
4. 选择 `E:\XAgent\browser_extension` 文件夹

扩展会自动连接本地 WebSocket 服务 `ws://127.0.0.1:8765/browser`。

### 支持的命令

`status`、`tabs`、`activate_tab`、`new_tab`、`navigate`、`snapshot`、`click`、`type`、`press`、`scroll`、`eval`、`screenshot`

详见 [browser_extension/README.md](browser_extension/README.md)。

---

## 架构说明

### Agent 循环

```
┌─────────────────────────────────────────┐
│  outer_loop()                           │
│  └── 持续读取用户输入，调用 inner_loop()   │
│                                         │
│  inner_loop()                           │
│  ├── 1. 将用户消息加入历史               │
│  ├── 2. 调用 LLM 流式生成                │
│  ├── 3. 解析响应：自然语言 / 工具调用      │
│  ├── 4. 若是工具调用 → 执行工具           │
│  ├── 5. 将工具结果加入历史               │
│  └── 6. 回到步骤 2，直到输出自然语言       │
└─────────────────────────────────────────┘
```

### 消息处理

- **UserMessageHandeler**：将用户输入标准化为 `{role: "user", content: ...}`
- **LlmMessageHandeler**：解析 LLM 流式输出，区分文本块和工具调用块，支持 OpenAI 和 Anthropic 两种协议格式

### 模型客户端

`ModelClient` 统一封装了：
- 配置文件加载与校验
- OpenAI / Anthropic SDK 初始化
- 流式响应生成（支持 `raw=True` 返回原始 chunk）
- 消息格式转换（system 消息提取、参数合并等）

---

## 宪法规则（核心约束）

Agent 的最高行为准则来自 `memory/meta/constitution.md`：

1. **任务未完成时必须包含工具调用**；完成或无法继续时用自然语言总结
2. **每次含工具调用的回复前**需输出 `<summary></summary>` 包裹的调用描述
3. **不可逆/危险操作前**必须使用 `ask_user` 获取用户授权
4. **禁止猜测路径或网址**，必须设法获得确切信息
5. **禁止无效死循环**，三次失败后需向用户反馈
6. **编辑已有文件优先使用 `file_patch`**，而非 `file_write`
7. **没有现成工具时编写代码**，用 `code_run` 执行，Python 优先

---

## 注意事项

- `config.yaml` 包含 API Key，**请勿提交到公共仓库**。项目已提供 `config_sample.yaml` 作为模板
- 运行前请确保已安装浏览器扩展（见下方说明）
- `file_write` 会直接覆盖文件，建议优先使用 `file_patch`
- 浏览器扩展使用 `debugger` 权限，Chrome 会提示"扩展正在调试此浏览器"
- `code_run` 在本地直接执行代码，注意避免运行不可信代码

---

## License

MIT
