# CabinPilot · 智能座舱 Agent

**用中文对话操作模拟座舱，在工作台查看执行过程、工具结果和最新车况。**

对 CabinPilot 说「把空调调到 24 度」，再说「再低两度」，它会沿用前一轮的空调目标，把温度调至 22℃。例如，遇到「前挡玻璃起雾了」，它会先询问是否打开除雾，收到确认后才执行。工作台还支持路线规划、附近地点查询、天气和新闻。

`Python` · `LangGraph` · `FastAPI` · `Next.js` · `SQLite`

[快速开始](#快速开始) · [演示场景](#演示场景) · [执行架构](#执行架构) · [测试与评测](#测试与评测)

![CabinPilot 座舱控制台，展示车辆状态、手动控制和前挡除雾确认对话](docs/screenshots/cabinpilot-console.png)

所有车控动作均在本地车辆模拟器中执行。开窗车速阈值是本项目的仿真规则。

## 快速开始

需要 **Python 3.11+、Node.js 20.9+ 和 npm**。在项目根目录运行以下命令，启动器会检查并安装缺失的依赖。首次安装需要联网。

```bash
python scripts/start_web.py demo
```

打开 [座舱工作台](http://127.0.0.1:3000) 或 [FastAPI 接口文档](http://127.0.0.1:8000/docs)。`demo` 模式无需模型密钥，通过本地规则体验多轮调温、除雾确认和开窗拦截。演示模式中的偏好保存在当前进程中。

### 启用 Agent 模式

将 [.env.example](.env.example) 复制为项目根目录的 `.env`，填写以下三项。模型服务需要兼容 OpenAI API 并支持 Tool Calling。

```dotenv
API95_BASE_URL=https://your-model-provider.example/v1
API95_MODEL=your-tool-calling-model
API95_KEY=your-private-api-key
```

```bash
python scripts/start_web.py real
```

`real` 模式启用 LangGraph、SQLite 持久化和模型兜底。Windows 也可运行 `.Start_CabinPilot.bat demo` 或 `.Start_CabinPilot.bat real`。提交代码时使用 `.env.example` 作为配置模板，私有 `.env` 和本地数据库已在 [.gitignore](.gitignore) 中排除。

### 可选 · 启用 BGE 语义候选

在同一个 Python 环境中安装依赖、下载模型，再启动 Agent 模式。

```bash
python -m pip install -r requirements.txt -r requirements-web.txt -r requirements-embeddings.txt
python -m scripts.download_model
python scripts/start_web.py real
```

默认权重目录是 `models/bge-small-zh-v1.5/`，可通过 `CABINPILOT_BGE_DIR` 配置。权重由脚本单独下载，缺少权重时使用 TF-IDF。 [BGE-small-zh-v1.5 模型说明](https://huggingface.co/BAAI/bge-small-zh-v1.5)

## 演示场景

| 想验证什么 | 怎么操作 | 在工作台看什么 |
| --- | --- | --- |
| 多轮车控 | 「把空调调到 24 度」→「再低两度」 | 目标温度从 24℃ 变为 22℃。还可控制风量、内外循环、车窗和前挡除雾。 |
| 动作确认 | 关闭除雾后说「前挡玻璃起雾了」，再回复「嗯呢」 | 第一句产生待确认建议，第二句开启除雾。 |
| 安全拦截 | 模拟车速设为 100 km/h，车窗保持关闭，再说「打开车窗」 | 执行轨迹显示拦截原因，车窗保持关闭。仿真策略从 80 km/h 起限制开窗。 |
| 跨会话偏好 | 在 `real` 模式说「请记住，我习惯空调 24 度，风量三档，默认内循环」。新建会话后说「把空调调到我喜欢的温度」 | 「长期记忆」显示保存的偏好，同一用户的新会话读取 24℃。 |
| 网页内导航 | 在「出行与信息」将起点设为「杭州西湖」、终点设为「杭州东站」 | 地图显示驾车线路、里程和预计耗时。也可查询附近充电站、城市天气和 ZAKER 新闻。 |
| 有依赖的复合任务 | 在 `real` 模式说「先查南京天气，同时查看当前座舱状态；都成功后再把风量调到三档」 | 两项查询均成功后才调风量。任一前置步骤失败，对应依赖步骤会被跳过。 |

![CabinPilot 出行与信息页面，展示杭州西湖至杭州东站的驾车路线、里程与预计耗时](docs/screenshots/cabinpilot-route.png)

截图回放了已保存的 OSRM 路线记录。默认地图方案无需地图 Key，在线地点查询、算路、天气和新闻依赖外部服务。路线与耗时以本次查询结果为准。 [OpenStreetMap 地图数据署名](https://www.openstreetmap.org/copyright)

## 执行架构

![CabinPilot Agent 模式执行架构，从工作台和会话上下文进入分层路由，经授权与车况校验执行工具，再返回回复、状态和轨迹](docs/images/cabinpilot-architecture.png)

- **分层意图路由。** 明确指令走规则，省略设备或目标的追问结合最近有效上下文解析，其余请求交给大模型。启用 BGE 后，符合条件的隐含舒适需求会由字符 TF-IDF 和 BGE 各占 50% 排序，将前两项候选交给大模型结合原话和前文判断。 [路由](app/agent/router.py) · [融合评分](app/agent/semantic.py)
- **授权与车况校验。** 工具派发时核对用户原话、目标参数、会话和待确认动作。执行前再检查当前模拟车况。工作台可以查看本轮采用的意图层、工具参数和执行结果。 [派发策略](app/safety/dispatch_policy.py) · [仿真安全策略](app/simulator/safety_policy.py) · [轨迹接口](app/web_api/service.py)
- **复合任务调度。** 对带有明确依赖且能由规则解析的请求构建有向无环图（DAG）。后续步骤根据已验证的工具结果推进。工具循环设有轮次与调用次数限制。 [任务 DAG](app/agent/task_dag.py) · [执行预算](app/agent/harness.py)
- **会话与偏好持久化。** SQLite Checkpointer 按会话保存对话上下文，SQLite Store 按用户保存温度、风量和循环偏好。本地数据库默认位于 `data/`。 [LangGraph 工作流](app/agent/graph.py) · [偏好存储](app/memory/store.py)
- **地图与信息服务。** Photon 解析地点，Overpass 查询附近兴趣点，OSRM 规划路线，由 Leaflet 在网页中呈现。天气由 Open-Meteo 提供，新闻默认使用 ZAKER。 [地图服务](app/services/travel.py) · [信息服务](app/services/information.py)

## 测试与评测

在项目根目录运行离线回归，覆盖 Python 测试、评测数据校验、授权检查和 DAG 对照。

```bash
python -m pip install -r requirements.txt -r requirements-web.txt
python evaluate.py
```

本版本复跑通过 **297 项 Python 测试**和 **31/31 项授权派发与执行检查**。1 项真实模型集成测试默认跳过。Next.js 生产构建通过，可用 `npm --prefix web ci` 和 `npm --prefix web run build` 复现。

### 隐含舒适意图候选排序

使用 120 条样本校准分数，在 80 条开发可见样本上比较三个方案的首选意图准确率。该指标衡量候选排在首位的准确性。实际车控还要经过建议确认与工具授权。

| 候选排序方式 | Top-1 准确率 |
| --- | ---: |
| 字符 TF-IDF | 72.5%（58/80） |
| BGE-small-zh-v1.5 | 68.8%（55/80） |
| TF-IDF + BGE 等权融合 | **75.0%（60/80）** |

```bash
python -m scripts.evaluate_embedding --model-dir models/bge-small-zh-v1.5 --hybrid
```

### 路由与 DAG 离线对照

20 个开发可见场景覆盖直接指令、间接表达和复合任务。三组共享执行授权与依赖检查，使用固定服务数据和脚本化模型响应。请求次数用于比较同一组场景的调度行为。

| 方案 | 场景通过数 | 脚本化模型请求数 |
| --- | ---: | ---: |
| 基线 | 20 / 20 | 38 |
| 分层意图路由 | 20 / 20 | 11 |
| 分层意图路由 + DAG | 20 / 20 | **3** |

真实模型评测使用 `.env` 中配置的模型服务，主回归测试划分含 63 个场景。报告默认输出至 `evaluation_reports/final_eval/`。 [评测数据与复现说明](evaluation/README.md)

```bash
python evaluate.py --live --track main
```

## 项目目录

| 路径 | 内容 |
| --- | --- |
| [app/agent/](app/agent/) | LangGraph 编排、意图路由、多轮状态和 DAG 调度 |
| [app/safety/](app/safety/) · [app/simulator/](app/simulator/) | 工具授权、动作确认、车辆状态与仿真策略 |
| [app/memory/](app/memory/) | 用户偏好提取、查询和 SQLite 存储 |
| [app/services/](app/services/) | 地点、路线、天气、新闻和网页查询 |
| [app/web_api/](app/web_api/) · [web/](web/) | FastAPI 接口与 Next.js 工作台 |
| [evaluation/](evaluation/) · [tests/](tests/) | 评测数据、复现实验及自动化回归 |
