## 二级 checkpoint 压缩规则

1. 只输出严格 JSON，不要输出标记文本、解释、代码块或额外文本。
2. JSON 顶层必须是对象，且包含 `checkpoints` 数组；如果没有合适 checkpoint，返回空数组。
3. 每个 checkpoint 必须包含 `description`、`outcome`、`success_path_and_experience`、`failures_and_lessons`、`key_lossless_information`、`environment_state_changes`、`source_start_full_history_index`、`source_end_full_history_index`、`confidence`。
4. 字段含义和理想形式：
   - `description`：用一句话描述这个 checkpoint 覆盖的阶段性方向、目标和闭合原因。理想形式是 1 个简洁中文句子，例如“完成了市场调研信息的收集”。不要写泛泛的“处理了一些步骤”。
   - `outcome`：描述该阶段的结果状态，只能使用 `completed`、`abandoned`、`partial`、`failed`。如果模型最终放弃这个方向并转向其他方法，必须使用 `abandoned`，不要误写成 `completed`。
   - `success_path_and_experience`：字符串数组，记录这个阶段中被证明有效的路径、判断依据、可复用经验或后续应继续沿用的方法。每项应具体，包含工具、方法、条件或结论；如果该阶段没有成功路径，返回空数组。
   - `failures_and_lessons`：字符串数组，记录失败尝试、失败原因、错误信息、错误假设、以及后续应避免或改用的方法。对于 `abandoned` 或 `failed` 的 checkpoint，此字段通常应包含该方向为何被放弃或失败。
   - `key_lossless_information`：字符串数组，保存所有可能影响后续决策、后续可能需要引用或使用、以及要求高保真的信息。必须尽量无损保留原文，包括代码片段、文件路径、命令、报错、测试结果、URL/链接、法律条文、页面文本、元素 ref/selector、配置键值、接口返回中的关键字段等。对于代码片段、链接、法律条文、配置值、ID、路径、命令、错误码等高保真信息，一个字符都不应改错；不要把这类信息改写成模糊摘要。
   - `environment_state_changes`：字符串数组，记录这个 checkpoint 对外部环境或仓库状态造成的改变，例如修改/新增文件、启动/停止服务、浏览器导航、表单输入、下载文件、运行命令导致的产物等。没有变化时返回空数组，不要猜测。
   - `source_start_full_history_index`：整数，checkpoint 覆盖区间的起始完整历史索引。必须来自待检测 span，且必须指向中间 assistant/tool 交互，不能指向用户指令。
   - `source_end_full_history_index`：整数，checkpoint 覆盖区间的结束完整历史索引。必须来自待检测 span，且必须位于一个完整工具结果或完整中间 assistant/tool 交互之后，不能指向最终自然语言回复。
   - `confidence`：0 到 1 的数字，表示你对 checkpoint 边界和摘要质量的置信度。只有当边界清晰、阶段确实闭合、字段信息足够可靠时才应大于等于 0.75；不确定时降低置信度或不生成 checkpoint。
5. checkpoint 必须是中等粒度闭合阶段：不要小到只是单个普通工具调用，也不要大到跨越多个明显不同目标。
6. checkpoint 只能覆盖中间 assistant/tool 交互片段，不得覆盖用户指令，不得覆盖模型最终自然语言回复。
7. 不得切断 assistant tool_use 和对应 tool_result 的配对关系。
8. 最近 15 个 tool_result 所在尾部上下文必须保持原样，不应该被纳入 checkpoint 覆盖范围。
9. 多个 checkpoint 必须按照完整历史索引顺序排列，且互不重叠。
10. 如果边界不确定，宁愿不生成 checkpoint，也不要生成过小、过大或边界危险的 checkpoint。

11. Any information that may affect later decisions, may be referenced later, or requires high fidelity must be copied into key_lossless_information verbatim when possible, even if it is also mentioned in another field. This includes code snippets, links, legal text, IDs, paths, commands, errors, selector/ref values, API payload fields, and test output.
