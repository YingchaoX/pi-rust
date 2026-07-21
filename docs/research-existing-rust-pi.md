# Pi Agent 的 Rust 复刻现状与可行性

> 调研日期：2026-07-21。范围限定为官方仓库、仓库源码/README、许可证和 crates.io；“现有项目”不保证穷尽，但足以回答是否已有 Rust 实现。

## 结论

可以做，而且已经有多人做过。当前至少有五个明确自称为 Pi/pi-mono 的 Rust port、rewrite 或 reimplementation 的公开仓库。若目标是学习 agent harness，仍然很值得自己实现，但不建议把目标定成“完整功能对齐当前 Pi”：原项目已经包含统一多 provider API、agent loop、TUI、会话树/压缩、四种运行模式、扩展、skills、认证等多个相对独立的系统。[Pi 官方仓库](https://github.com/earendil-works/pi) 将核心拆为 `pi-ai`、`pi-agent-core`、`pi-coding-agent` 和 `pi-tui`；[agent-core 文档](https://github.com/earendil-works/pi/tree/main/packages/agent) 也清楚展示了核心循环的事件流、工具执行、steering/follow-up 与取消语义。

最合适的学习目标是先复刻“harness 内核”，而不是复刻整个产品：一个 provider、流式事件、工具调用循环、四个内置工具、取消和最小 JSONL 会话已经足以覆盖最重要的知识。

## 已有 Rust 实现

| 项目 | 官方自述的定位与范围 | 许可证/注意事项 |
| --- | --- | --- |
| [`Dicklesworthstone/pi_agent_rust`](https://github.com/Dicklesworthstone/pi_agent_rust) | 从零 Rust port，目标很大：交互/print/JSON/RPC/SDK、10 个原生 provider 模块、会话、压缩以及 QuickJS 扩展兼容。README 明确称其采用“specification-first porting”而非逐行翻译；截至调研日已有正式 releases。[README](https://github.com/Dicklesworthstone/pi_agent_rust#readme) / [Cargo.toml](https://github.com/Dicklesworthstone/pi_agent_rust/blob/main/Cargo.toml) | **不是标准 MIT。** [LICENSE](https://github.com/Dicklesworthstone/pi_agent_rust/blob/main/LICENSE) 带有 “OpenAI/Anthropic Rider”，不向 OpenAI、Anthropic 及其关联/代理方授予权利，并限制向其提供软件及衍生作品。不要从该仓库复制代码到本项目，尤其本项目正在由相关 AI 工具协助开发。 |
| [`c4pt0r/pie`](https://github.com/c4pt0r/pie) | Rust rewrite；除读写文件、shell、多 provider 和可恢复会话外，还发展出 MCP、cron/triggers、stateful loops 等自己的自动化方向。[README](https://github.com/c4pt0r/pie#readme) | [标准 MIT](https://github.com/c4pt0r/pie/blob/main/LICENSE)。功能方向已超出“忠实复刻”，更适合作为不同设计取舍的参考。 |
| [`OdradekAI/opi`](https://github.com/OdradekAI/opi) | 可嵌入、多 provider 的 Rust agent runtime，支持 TUI、一次性 CLI、NDJSON 和 RPC。官方明确说只重实现选定的 Pi 思想，**不兼容 Pi API/配置**，0.x wire/session/extension 等接口仍不稳定。[README](https://github.com/OdradekAI/opi#readme) | 仓库标示 [MIT](https://github.com/OdradekAI/opi/blob/main/LICENSE)。适合观察 Rust workspace/API 的拆分方式。 |
| [`nktkt/pi`](https://github.com/nktkt/pi) | 聚焦核心 agent loop，workspace 对应 `pi-ai`、`pi-agent`、`pi-coding-agent`；支持 Anthropic、OpenAI、Google/OpenAI-compatible、会话和基础 CLI，明确未移植 Pi TUI/web UI。[README](https://github.com/nktkt/pi#readme)；其 runtime 还以 [`pi-ai`](https://crates.io/crates/pi-ai)、[`pi-agent`](https://crates.io/crates/pi-agent) 发布。 | [标准 MIT](https://github.com/nktkt/pi/blob/main/LICENSE)。与“学习 harness 的最小范围”最接近。 |
| [`0x68616F4C/pi-agent-rs`](https://github.com/0x68616F4C/pi-agent-rs) | 三 crate 对应原项目的 AI、agent 与 coding-agent；README 列出 Anthropic/OpenAI、SSE、agent loop、steering/follow-up、四工具、print/JSON/RPC 和压缩。[README](https://github.com/0x68616F4C/pi-agent-rs#readme) | GitHub API 未识别出许可证，仓库根目录也未展示 LICENSE；在许可证澄清前不应复制其代码。 |

另有较小的中文项目 [`nanbeilvdougao/Pi_Rust`](https://github.com/nanbeilvdougao/Pi_Rust)，自述为从零设计，包含 provider、权限、工具、TUI、session 和扩展宿主；仓库未展示明确许可证，因此同样只宜了解存在性，不宜复用代码。

## 为什么可行，以及真正难在哪里

Pi 的核心 agent harness 很小且边界清楚。官方 [`pi-agent-core` README](https://github.com/earendil-works/pi/tree/main/packages/agent) 给出的基本循环是：把用户消息加入上下文，流式请求模型；若 assistant 返回 tool calls，则校验和执行工具，把 tool results 加回上下文，再请求模型，直到模型停止；同时发出稳定的 lifecycle/message/tool events。这个状态机非常适合用 Rust 的 enum、trait、channel/stream 和 cancellation token 表达。

真正昂贵的是产品兼容性，而不是循环本身：

- provider 间消息、thinking block、tool-call ID、错误和 token usage 的归一化；
- SSE/stream 断线、重试、取消和半成品 assistant message 的一致语义；
- `bash` 子进程树的取消、超时与输出截断；
- 会话分支、恢复、跨模型切换与上下文压缩；
- 完整 TUI、认证/OAuth、模型目录，以及 JS/TS extensions 的兼容。

官方 coding-agent 默认只给模型 `read`、`write`、`edit`、`bash` 四个工具，并明确说明 Pi 默认以启动用户的权限运行，没有内置文件系统/进程/网络沙箱，需额外容器化。[官方 coding-agent README](https://github.com/earendil-works/pi/tree/main/packages/coding-agent) 因而既提供了很好的 MVP 边界，也提醒我们不能把“工具能执行”误当成“工具已安全”。

## 建议的学习版范围

建议按以下里程碑推进，每一步都能独立运行和测试：

1. **Harness 内核**：定义 `Message`、`ContentBlock`、`ToolCall`、`ToolResult`、`AgentEvent`；实现单线程、顺序工具执行的 turn loop。
2. **一个 provider**：先做 OpenAI-compatible Responses/Chat 之一，支持文本 delta、tool-call delta、usage 和取消。不要一开始追求多 provider。
3. **四个工具**：`read`、`write`、`edit`、`bash`；统一 schema 验证、错误作为 tool result、输出上限、cwd 边界和超时。
4. **可观察性与测试**：把 provider 抽象成 trait，用 scripted fake provider 对事件顺序、连续 tool turns、错误、取消和最大迭代数做确定性测试。
5. **最小 CLI/session**：print 模式优先；随后添加 JSONL append-only session 和 resume。最后才做交互 TUI。

第一阶段可以明确不做：OAuth、模型目录、自动压缩、会话树、MCP、skills、JS/TS extensions、图片和多 provider。这样项目仍然是一个真正可用的 harness，而不是另一个无限期的“Pi 全量重写”。

一个适合学习的 Rust workspace 可以只有三层：`pi-protocol`（纯类型）、`pi-agent`（loop + events + tool trait）、`pi-cli`（provider、工具和终端适配）。关键是让 agent loop 不依赖具体 HTTP 客户端、文件系统或终端，这样 harness 本身可由 fake provider/fake tools 完整测试。

## 许可证判断

原始 Pi 的根目录 [LICENSE](https://github.com/earendil-works/pi/blob/main/LICENSE) 是标准 MIT：允许使用、复制、修改、合并、发布、分发、再许可和销售，但复制或包含其“实质性部分”时必须保留版权与许可声明。因此，基于 `../pi` 学习和移植是可行的；若复制代码、测试 fixture、文档或其他实质性内容，应在本仓库保留原 MIT notice 和清晰 attribution。

为保持许可干净，建议本项目：

- 以原始 `earendil-works/pi` 的标准 MIT 源码/行为为基准；
- 优先根据公开接口、事件序列和黑盒测试重写 Rust 实现，并记录行为来源；
- 不复制无许可证仓库的代码；
- 不复制 `pi_agent_rust` 的代码，因为其 rider 明确限制 OpenAI/Anthropic 相关主体及其代理使用、分析和衍生；
- 项目若发布，可采用 MIT，并在 NOTICE/README 中说明“independent Rust learning implementation inspired by Pi”，避免让人误以为是官方发行版。

以上是工程层面的许可证阅读，不构成法律意见。

## 推荐下一步

先不要克隆任何现有 Rust port。直接从 `../pi/packages/agent` 提取一份很小的行为规格：事件顺序、tool-call 循环、错误结果、取消、最大迭代数。然后在本仓库先写 fake provider 的 conformance tests，再实现第一版 loop。这样学习到的是 harness 的核心设计，而不是把另一个 Rust port 再抄一遍。
