# CabinPilot · 智能座舱 Agent

**用中文对话控制模拟座舱，查询出行信息，并在同一个工作台查看车辆状态和执行轨迹。**

CabinPilot 将多轮意图识别、工具授权和车辆状态校验接入 LangGraph 工作流。用户可以追问“再低两度”、保存空调偏好，或组合天气查询与座舱操作。Next.js 工作台提供免模型密钥的演示模式，配置模型后可以体验完整的 Agent 流程。

`Python` · `LangGraph` · `FastAPI` · `Next.js` · `SQLite`

## 能演示什么

| 功能 | 可以试的指令或操作 | 观察结果 |
| --- | --- | --- |
| 多轮模拟车控 | “把空调调到 24 度” → “再低两度” | 控制台显示目标温度调整为 22℃。还支持风量、车窗、内外循环和前挡除雾 |
| 车况安全校验 | 将模拟车速设为 100 km/h，再说“打开车窗” | 执行轨迹显示拦截原因，车窗保持关闭 |
| 座舱偏好 | “请记住，我习惯空调 24 度” | 在偏好页查看保存结果。真实模式使用 SQLite 持久化，演示模式在当前进程保存 |
| 高德导航 | “导航去杭州东站” | 返回免 Key 的高德官方链接，打开高德后选择地点并规划路线 |
| 天气与新闻 | 在「出行与信息」中查北京天气，或搜索“新能源汽车”新闻 | 天气来自 Open-Meteo。ZAKER 新闻支持关键词和头条查询，关键词留空即可查看头条 |
| 复合任务 | “先查南京天气，同时查看当前座舱状态；都成功后再把风量调到三档” | 在真实模式查看任务步骤。两项查询成功后才执行调风量，前置查询失败时跳过依赖步骤 |

车控使用本地模拟器。天气和新闻需要访问外部服务，可直接在「出行与信息」页查询。通过对话查询新闻时使用真实模式。

## 快速开始

需要 **Python 3.11+、Node.js 20.9+ 和 npm**。首次启动会安装依赖，需要联网。

**Windows** 下克隆仓库或解压源码，双击根目录的 [Start_CabinPilot.bat](Start_CabinPilot.bat)。也可以在项目根目录通过 Python 启动演示模式。

```powershell
python scripts/start_web.py demo
```

前端位于 [http://127.0.0.1:3000](http://127.0.0.1:3000)，后端 API 文档位于 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)。默认演示模式可以体验模拟车控、执行轨迹和高德地图入口。

### 配置真实模式

在项目根目录复制配置模板。

```powershell
Copy-Item .env.example .env
```

在本地 `.env` 填写 OpenAI 兼容接口地址、模型名称和私有密钥。

```dotenv
CABINPILOT_WEB_MODE=real
API95_BASE_URL=https://your-model-provider.example/v1
API95_MODEL=your-tool-calling-model
API95_KEY=your-private-api-key
```

保存后重启启动器，或执行 `python scripts/start_web.py real`。真实模式将会话检查点和座舱偏好分别保存在 `data/` 下的 SQLite 数据库。Git 已忽略本地 `.env` 和数据库。

地图默认使用 `CABINPILOT_MAP_PROVIDER=amap_uri`。如果需要在应用内返回结构化路线数据，可切换为 `amap_web` 并配置 `CABINPILOT_AMAP_KEY`。可选项见 [.env.example](.env.example)。

## 工作原理

```mermaid
flowchart TD
    Input["中文输入与会话状态"] --> Route["规则匹配 → 上下文解析"]
    Route -->|本地命中| Guard["工具参数与用户授权校验"]
    Route -->|交给模型| Model["LLM 生成工具候选"]
    Route -->|需要澄清| Reply["回复、车辆状态与执行轨迹"]
    Model --> Guard
    Guard -->|允许执行| Tools["模拟车控或信息查询"]
    Guard -->|拒绝或待确认| Reply
    Tools -->|回填结果| Reply
```

- **分层意图路由**处理明确车控、跨轮引用和长尾表达。规则处理可直接识别的指令，上下文层解析设备焦点和相对调整，模型处理本地路由未解决的请求。
- **执行授权与安全校验**核对用户原话、待确认操作与工具参数。模拟车速达到 80 km/h 时，开窗请求会被拦截。
- **复合任务执行**将明确的步骤依赖组织成 DAG。每个节点根据前置工具结果决定继续、等待或跳过。
- **偏好与会话存储**使用独立的 SQLite Store 和 Checkpointer，分别保存用户偏好和按线程隔离的对话状态。

## 测试与评测

在项目根目录安装完整后端依赖，再运行离线评测。

```powershell
python -m pip install -r requirements.txt -r requirements-web.txt
python evaluate.py
```

| 检查 | 当前源码版本的验证结果 |
| --- | --- |
| Python 回归测试 | **286 项通过**，1 项真实模型集成测试按配置跳过 |
| 授权派发与执行检查 | **31 / 31** 通过 |
| 前端构建 | `npm run build` 通过 |
| 演示启动 | 验证了前端、健康检查、模拟温度调整与免 Key 高德链接 |

**DAG 离线对照**使用 20 个开发可见场景，包含直接指令、间接表达和复合任务。各组共享执行授权和依赖检查。

| 方案 | 用例通过 | 脚本化模型请求数 |
| --- | ---: | ---: |
| 基线 | 20 / 20 | 38 |
| 分层意图路由 | 20 / 20 | 11 |
| 分层意图路由 + DAG | 20 / 20 | 3 |

以上对照使用固定服务数据与脚本化模型响应，请求数用于比较同一组场景的调度行为。真实模型评测需要本地模型配置，主回归的测试划分包含 63 个场景。

```powershell
python evaluate.py --live --track main
```

评测输出位于 `evaluation_reports/final_eval/`。场景覆盖、分项命令和检索对照见 [评测说明](evaluation/README.md)。

## 目录与阅读顺序

| 路径 | 内容 |
| --- | --- |
| [app/agent/](app/agent/) | LangGraph 工作流、分层路由、对话状态与 DAG |
| [app/safety/](app/safety/) · [app/simulator/](app/simulator/) | 工具派发授权、车辆状态和模拟安全策略 |
| [app/memory/](app/memory/) | 座舱偏好提取与 SQLite 存储 |
| [app/services/](app/services/) | 地图、地点、天气、ZAKER 新闻和网页检索 |
| [app/web_api/](app/web_api/) · [web/](web/) | FastAPI 后端和 Next.js 工作台 |
| [tests/](tests/) · [evaluation/](evaluation/) | 回归测试、评测数据与复现说明 |
