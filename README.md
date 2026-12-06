# CabinPilot · 智能座舱 Agent

**用中文对话控制模拟座舱，查询出行信息，并在同一个工作台查看车辆状态和执行轨迹。**

CabinPilot 将多轮意图识别、工具授权和车辆状态校验接入 LangGraph 工作流。用户可以追问“再低两度”、保存座舱偏好，或组合天气查询与座舱操作。车辆动作由本地模拟器执行，Next.js 工作台展示回复、执行轨迹和车况。

`Python` · `LangGraph` · `FastAPI` · `Next.js` · `SQLite`

![CabinPilot 座舱控制台，显示车辆状态、模拟车控和前挡除雾确认对话](docs/screenshots/cabinpilot-console.png)

## 功能与示例

| 功能 | 可以试的指令或操作 | 观察结果 |
| --- | --- | --- |
| 多轮模拟车控 | “把空调调到 24 度” → “再低两度” | 控制台显示目标温度调整为 22℃。还支持风量、车窗、内外循环和前挡除雾 |
| 车况安全校验 | 将模拟车速设为 100 km/h，再说“打开车窗” | 执行轨迹显示拦截原因，车窗保持关闭 |
| 座舱偏好 | “请记住，我习惯空调24度，风量三档，默认内循环” | 在「长期记忆」页查看保存结果。同一用户可以在新会话中继续使用这些偏好 |
| 网页内路线规划 | “从杭州西湖到杭州东站，规划驾车路线” | 默认使用 OpenStreetMap，在座舱网页内显示路线、里程、预计耗时和途经点 |
| 附近地点查询 | “查杭州西湖附近的充电站” | 返回附近兴趣点的名称、地址、距离和地图来源 |
| 天气与新闻 | 在「出行与信息」中查北京天气，或搜索“新能源汽车”新闻 | 天气来自 Open-Meteo。ZAKER 新闻支持关键词和头条查询，关键词留空即可查看头条 |
| 复合任务 | “先查南京天气，同时查看当前座舱状态；都成功后再把风量调到三档” | 两项查询成功后才执行调风量，前置查询失败时跳过依赖步骤 |

![CabinPilot 网页内导航，从杭州西湖到杭州东站，显示路线、里程和预计耗时](docs/screenshots/cabinpilot-route.png)

上图为工作台回放已保存的 OSRM 路线记录。在线地点查询、算路、天气和新闻依赖外部服务。底图数据来自 [OpenStreetMap](https://www.openstreetmap.org/copyright)。

## 快速开始

需要 **Python 3.11+、Node.js 20.9+ 和 npm**。首次启动会安装依赖，需要联网。

### 配置模型

克隆仓库或解压源码后，在项目根目录准备本地配置。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在本地 `.env` 填写 OpenAI 兼容接口地址、模型名称和私有密钥。

```dotenv
CABINPILOT_WEB_MODE=real
API95_BASE_URL=https://your-model-provider.example/v1
API95_MODEL=your-tool-calling-model
API95_KEY=your-private-api-key
CABINPILOT_MAP_PROVIDER=osm
CABINPILOT_BGE_DIR=models/bge-small-zh-v1.5
```

### 安装 BGE

在用于启动项目的 Python 环境中安装依赖并下载权重。脚本下载固定版本的 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)，并校验权重文件。

```powershell
python -m pip install -r requirements.txt -r requirements-web.txt -r requirements-embeddings.txt
python -m scripts.download_model
```

如果已经下载过权重，将模型目录放到 `models/bge-small-zh-v1.5/` 即可。缺少本地模型时使用 TF-IDF。Git 会忽略 `models/`，模型权重可独立下载。

### 启动工作台

在项目根目录打开 PowerShell，运行 Windows 启动脚本。显式传入 `real` 可以直接指定本次启动方式。

```powershell
.\Start_CabinPilot.bat real
```

也可以在当前 Python 环境中运行 `python scripts/start_web.py real`。

前端位于 [http://127.0.0.1:3000](http://127.0.0.1:3000)，后端 API 文档位于 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)。会话检查点和座舱偏好分别保存在 `data/` 下的 SQLite 数据库。Git 已忽略本地 `.env` 和数据库。

默认地图配置是 `CABINPILOT_MAP_PROVIDER=osm`，网页内路线规划依赖联网，无需地图 Key。沿用旧版 `.env` 时，可将地图设置改为 `osm` 后重启。数据源和代理配置见 [.env.example](.env.example)。

## 工作原理

Next.js 工作台通过 FastAPI 把请求交给 LangGraph。每轮先读取有效会话、用户偏好和当前车况，再判断需要回复、追问还是调用工具。

```mermaid
flowchart TD
    Input["用户发送座舱指令"] --> Local{"规则或对话上下文能处理吗？"}
    Local -->|本地处理| Plan{"本轮需要调用工具吗？"}
    Local -->|隐含舒适需求| Fusion["TF-IDF 与 BGE 各占 50% 排序"]
    Fusion --> Model["大模型结合原话与上下文判断"]
    Local -->|其他待理解请求| Model
    Model -->|提出舒适调整| Output["返回回复、车况与执行轨迹"]
    Model --> Plan
    Plan -->|调用工具| Guard{"授权与安全校验"}
    Plan -->|回复或追问| Output
    Guard -->|通过| Execute["执行车控或信息查询"]
    Guard -->|拦截或需确认| Output
    Execute --> Output
```

| 机制 | 如何工作 | 源码 |
| --- | --- | --- |
| 分层意图识别 | 新请求先走规则，再结合前文处理“再低两度”等表达。隐含舒适需求用 TF-IDF 和 BGE 各占 50% 生成候选，大模型结合原话与上下文决定是否提出建议 | [意图路由](app/agent/router.py) · [融合打分](app/agent/semantic.py) |
| 多轮确认与车控安全 | “嗯呢”可以确认当前会话最新且有效的除雾提议。执行前校验动作和车况，模拟车速达到 80 km/h 时会拦截开窗 | [会话策略](app/agent/policy.py) · [工具授权](app/safety/dispatch_policy.py) |
| 任务依赖 | DAG 根据前置结果推进任务。例如天气和车况都查询成功后才调风量，前置失败时跳过对应步骤 | [任务 DAG](app/agent/task_dag.py) |
| 网页内导航 | Photon 解析地名，OSRM 算路，Leaflet 绘制线路。Overpass 查询附近地点。上游连接失败时提供高德入口 | [地图服务](app/services/travel.py) · [地图组件](web/components/route-map.tsx) |
| 会话与长期记忆 | SQLite Checkpointer 按会话保存上下文，SQLite Store 按用户保存温度、风量和空气循环偏好 | [工作流](app/agent/graph.py) · [记忆存储](app/memory/store.py) |

启用 BGE 后，可以说“风扇的风吹得太猛了”，在执行轨迹里查看 **TF-IDF + BGE**。模型提出减风建议后，回复“嗯呢”可确认当前动作。

## 测试与评测

在项目根目录安装完整后端依赖，再运行离线评测。

```powershell
python -m pip install -r requirements.txt -r requirements-web.txt
python evaluate.py
```

| 检查 | 结果 |
| --- | --- |
| Python 回归测试 | **297 项通过**，1 项真实模型集成测试需配置后运行 |
| 授权派发与执行检查 | **31 / 31** 通过 |
| 前端构建 | `npm run build` 通过 |

**语义候选排序**使用 80 条开发可见样本，两路分数均用独立的校准样本确定尺度。

| 打分方式 | 首选意图准确率 |
| --- | ---: |
| TF-IDF | 72.5%（58/80） |
| BGE | 68.8%（55/80） |
| TF-IDF + BGE 各占 50% | **75.0%（60/80）** |

这个指标衡量候选排序。最终是否发起车控建议由大模型结合对话判断。

```powershell
python -m scripts.evaluate_embedding --model-dir models/bge-small-zh-v1.5 --hybrid
```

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
