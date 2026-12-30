# 校园社群大模型推荐与内容审核平台（课程综合项目）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

> 当前仓库已在基线上完成修正、实验与文档补充：实验报告见 `docs/实验报告.md`，数字-脚本-种子-输出对应关系见 `docs/复现索引.md`，演示与答辩提纲见 `docs/演示脚本与答辩提纲.md`。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # 仅 numpy / fastapi / uvicorn
```

- 本机验证环境：Python 3.14.4（`C:/Users/user/AppData/Local/Programs/Python/Python314/python.exe`）。
- `requirements.txt` 已锁定版本：`numpy==2.5.5`、`fastapi==0.169.0`、`uvicorn==0.58.0`，避免不同数值环境导致报告数字漂移。
- 单元测试中的接口测试需要 `requests`，可执行 `pip install -r requirements-dev.txt`（含 `requests>=2.31`，并附带 `requirements.txt`）；`pytest`/`httpx` 为可选项，不安装也能跑通全部测试。

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all                   # 跑全部基线, 结果写入 reports/
python app/main.py                         # 打开 http://127.0.0.1:8000
```

### 2.1 运行方式（分模块命令）

以下命令均在仓库根目录执行；`python` 指已安装 `requirements.txt` 的解释器。

| 用途 | 命令 | 说明 / 输出 |
|---|---|---|
| 生成数据 | `python scripts/gen_data.py` | `seed=20260101`，生成 `data/` 下 6 个 CSV（320 用户 / 60 内容 / 5290 交互 / 900 文本 / 971 社交边 / 5290 情境）；提交前确认 `data/` 无 diff |
| 全部基线实验 | `python ml/train.py --all` | 依次跑有监督、K-Means、推荐对比、LLM 审核，写入 `reports/`（约 8s） |
| 单项基线 | `python ml/train.py --supervised` / `--cluster` / `--recommend` / `--llm` | 只跑对应实验，输出同名 `reports/*.json` 与 `*.md` |
| 超参数搜索 | `python ml/hpo.py` | 逻辑回归 24 组网格 + K-Means 多随机种子网格，输出 `reports/hpo_logreg.*`、`reports/hpo_kmeans.*` |
| 推荐多种子 | `python ml/exp_recommend.py` | 种子 42 / 1 / 2 重复评测，输出 `reports/recommend_multi.*`（约 7s） |
| 标注噪声分析 | `python scripts/analyze_label_noise.py` | groupB 标注一致性实验，输出 `reports/label_noise.*` |
| 误点鲁棒性 | `python scripts/exp_noise_recommend.py` | `is_noise=1` 过滤对比，输出 `reports/noise_robustness.*` |
| 收敛曲线图 | `python scripts/plot_hpo.py` | 由 `reports/hpo_*.json` 生成 `reports/hpo_logreg_loss.svg`、`reports/hpo_kmeans_inertia.svg` |
| 接口压测 | `python scripts/bench_api.py` | 启动 8012 端口子进程，HTTP 冷/热请求 P50/P95 与进程内分阶段耗时，输出 `reports/bench.*` |
| 单元测试 | `python -m unittest discover -s tests -v` | 26 项（ml 9 + llm_client 9 + api 8），接口测试固定使用 8011 端口 |
| 一键跑基线 | `bash scripts/run_all.sh` | 依次执行 `gen_data.py` 与 `train.py --all` |
| 只读全量校验 | `bash scripts/verify_all.sh` | 编译检查 + 26 项单元测试 + 数据规模与 `reports/` 关键指标核对；不重写 `data/` 与 `reports/`。若默认 `python` 未装依赖：`PYTHON=C:/Users/user/AppData/Local/Programs/Python/Python314/python.exe bash scripts/verify_all.sh` |
| 启动服务 | `python app/main.py` | 监听 `http://127.0.0.1:8000`，默认 `mock` 后端，可离线演示四页面闭环 |

## 3. 目录

```
ml/data.py                  数据加载、矩阵构建、切分、文本特征
ml/supervised.py            逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py               K-Means 与轮廓系数
ml/recommend.py             Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
ml/llm_client.py            国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py                 基线实验入口（--all / --supervised / --cluster / --recommend / --llm）
ml/hpo.py                   超参数搜索（逻辑回归网格 + K-Means 多种子）
ml/exp_recommend.py         推荐算法多种子重复评测
app/main.py                 FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录 / 统计 / 健康检查）
app/static/index.html       前端单页四区块（身份 / 发布 / 推荐流 / 审核记录）
scripts/gen_data.py         合成数据生成（seed=20260101）
scripts/run_all.sh          一键复现基线（gen_data + train.py --all）
scripts/verify_all.sh       只读校验（编译 + 单元测试 + 关键数字核对）
scripts/bench_api.py        推荐接口冷/热请求压测与 P95 分解
scripts/plot_hpo.py         由 HPO 结果生成收敛曲线 SVG
scripts/analyze_label_noise.py    标注一致性噪声影响分析
scripts/exp_noise_recommend.py    误点噪声对推荐指标鲁棒性实验
tests/test_ml.py            数据加载与核心推荐算法单元测试
tests/test_llm_client.py    证据抽取、JSON 解析、重试与降级单元测试
tests/test_api.py           FastAPI 接口冒烟测试（子进程 + requests，端口 8011）
reports/                    实验输出（JSON + Markdown + HPO 曲线 SVG）
data/                       合成数据 CSV（禁止手改）
docs/实验任务书.md          任务书源文件
docs/实验报告.md            实验报告（按评分表组织）
docs/不一致清单.md          基线与注释/实现不一致清单及修正依据
docs/复现索引.md            指标-脚本-种子-输出复现索引
docs/数据说明书.md          数据来源、规模、噪声与特征工程说明
docs/超参数选择论证.md      逻辑回归与 K-Means 选参论证
docs/推荐算法对比与冷启动改进.md  推荐对比与 SocialMF 冷启动改造记录
docs/选做_冷启动策略.md     选做加分项：冷启动策略实验记录
docs/性能优化报告.md        推荐接口性能优化与压测报告
docs/数据表与缓存设计.md    数据表、缓存设计与模块分工
docs/系统设计.md            系统架构、模块与接口流程设计
docs/接口文档.md            接口字段、示例与错误响应
docs/演示脚本与答辩提纲.md  3–5 分钟演示流程与预设问答
```

## 4. 提交规范

- 提交信息使用 `type(scope): 摘要` 格式，`type` 限定为 `feat` / `fix` / `docs` / `test` / `chore` / `perf`，例如 `feat(recommend): ...`、`fix(app): ...`、`docs(report): ...`、`test(ml): ...`、`perf(app): ...`。
- 每个独立任务单独提交，提交信息与任务文案保持一致；提交前先运行验证（至少 `bash scripts/verify_all.sh` 或对应单元测试），只提交真实可验证的改动。
- 禁止空提交、`--amend`、`rebase`、`force push`；禁止伪造提交时间；禁止修改 `data/` 下的 CSV 数据文件。

## 5. 成员分工

| 成员 | 姓名 | 主要分工 |
|---|---|---|
| 成员A | 王梦齐 | 基线复现与不一致清单、数据与特征工程、有监督/聚类/推荐/超参数实验、SocialMF 冷启动改造、LLM 审核与证据回溯改造、推荐接口性能优化、Web 与测试、系统/接口/数据/性能/复现文档 |
| 成员B | 待补 | 姓名与具体分工待确认（按两人实际贡献补充，并同步更新 `docs/实验报告.md` 第 9 节） |

> 说明：截至本批提交，仓库 `git log` 中提交作者均为成员A 王梦齐；成员B 的姓名、分工与贡献占比待两人核对后填写。

## 6. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。
