# GAIA 评测（可复现版）

`eval/run_gaia.py` 在 `data/GAIA/all.json`（165 题）上跑 Noema，并输出 Pass@1、成本、折叠统计和 fold / nofold 配对对比。

## 快速开始

```bash
pip install -r requirements.txt
pip install pytest openpyxl pandas pypdf     # pytest 用于单测；后三个让 Agent 能用 Python 读 xlsx / pdf 附件

# 1. 单测（不调用模型）
python -m pytest tests/test_gaia_eval.py -q

# 2. 先看会选中哪些题
python -m eval.run_gaia run --name pilot --types text --limit 50 --dry-run

# 3. 冒烟：2 题，确认 API、MCP 浏览器都正常
python -m eval.run_gaia run --name smoke --types text --limit 2 --modes fold

# 4. 正式：同一批题跑两组
python -m eval.run_gaia run --name pilot --types text --limit 50 --modes fold,nofold --workers 2

# 5. 汇总（价格按你用的模型填，单位：美元 / 百万 token）
python -m eval.run_gaia report --name pilot --price-in 0.27 --price-out 1.10
```

中断后重新执行同一条 `run` 命令即可续跑：已有结果的题会跳过；加 `--retry-errors` 会重跑出错或超时的题。

## 用 Claude API

`.env` 示例（删掉或注释掉原来的 `API` / `APIKEY` 两行，否则它们优先级更高）：

```env
ANTHROPIC_API_KEY=sk-ant-...
MODEL=claude-haiku-5-5
# 走公司或团队的中转时再加这一行；即使 URL 里没有 /anthropic，也会按 Anthropic 协议调用
# ANTHROPIC_BASE_URL=https://your-relay.example.com
# 通用网关的 URL 看不出协议时，可以显式指定：anthropic 或 openai
# NOEMA_PROTOCOL=anthropic
```

Claude Haiku 5.5 的价格按单次请求的 prompt 长度分档：不超过 100K token 时，输入 $0.10、输出 $0.50（每百万 token）；超过 100K 后变成 $0.50 / $2.50。所以：

- 汇总时传入 `--price-in 0.10 --price-out 0.50`。如果 `report.md` 里的平均峰值上下文超过 100K，这个成本是低估的
- 想把每次请求都控制在 100K 以内，可以加 `--context-window 96000`：fold 组约 67K 时折叠，nofold 组超过 96K 记为溢出。这本身也是一个合理的实验设定（"在 96K 预算下"），写结果时注明即可
- 先跑 smoke，用 `report.md` 里的平均输入 / 输出 token 乘以题数和组数，估算正式实验的花费

**Prompt caching**：直连官方 API 时自动开启；走中转时加 `NOEMA_PROMPT_CACHE=1`（中转不支持就设为 `0`）。agent 循环里每轮都会重发整段历史，开启缓存后，重复的前缀按 0.1 倍输入价计费。`report.md` 里会显示每组的缓存命中率。

**预算上限**：加 `--budget-usd 2.0`（需同时给出 `--price-in`、`--price-out`），花到上限就不再调度新题。任务按"同一题 fold、nofold 连着跑"的顺序排，提前停下时手里也都是完整的配对。之后提高预算、重新执行同一条命令，就会从停下的地方接着跑。

小预算推荐的参数组合：

```bash
# 冒烟：2 题 × 2 组，先看每题实际花多少钱、缓存命中率多少
python -m eval.run_gaia run --name smoke --types text --limit 2 --modes fold,nofold \
  --max-turns 15 --context-window 96000 --price-in 0.10 --price-out 0.50 --budget-usd 0.30

# 先导实验：最多 40 题，花到 $2 就停
python -m eval.run_gaia run --name pilot --types text --limit 40 --seed 42 --modes fold,nofold \
  --max-turns 15 --context-window 96000 --price-in 0.10 --price-out 0.50 --budget-usd 2.0
```

## 两组对照

| 模式 | 含义 |
|---|---|
| `fold` | Noema 原样：模型可主动调 `compact_context`，并在达到上下文 70% 时自动结构化折叠 |
| `nofold` | 同一个 harness，去掉 `compact_context` 工具、自动折叠，以及提示词里提到折叠的那一行；**轻量的工具结果压缩保留**，所以这组对照只隔离"结构化会话折叠"这一个变量 |

GAIA 题的上下文通常远小于 200k，默认设置下折叠可能很少触发，两组差别也就不明显。想专门考察长程行为时，用 `--context-window 32000` 模拟一个小窗口：`fold` 组会在 22.4k 左右折叠，任何一组超过 32k 都会记为 `context_overflow`。**写结果时必须注明用的是哪个窗口。**

## 每题的隔离方式

- 每题一个子进程、一个空工作目录（默认放在系统临时目录 `noema-gaia-eval/`，不在仓库里，避免 git status、CLAUDE.md、项目 Skills 混进提示词）
- 附件复制进工作目录；标准答案只在父进程里用来打分，worker 拿不到
- 权限模式为 `acceptEdits`：危险 shell 命令自动拒绝，只允许在工作目录内新建文件
- 关闭在线 Skill 自进化；默认也关闭 Skills 检索（`--with-skills` 可以打开，正好用来做 Skills 的消融）
- 轮数用完或忘了按模板作答时，追加一轮"不许再用工具，直接给答案"，结果里记为 `forced_final`

## 产物

```
eval/runs/<name>/
  manifest.json            # 题目列表、随机种子、模型、配置、git commit
  report.md / report.json
  <mode>/<task_id>/
    result.json            # 预测、是否正确、token、轮数、折叠次数和触发方式、耗时
    trajectory.json        # 完整消息历史 + 折叠记忆 + 每次调用的输入 token 序列
    stdout.log             # Agent 终端输出
```

## 打分

`eval/gaia_scorer.py` 复刻了 GAIA 官方的 `question_scorer`：数字去掉 `$ % ,` 后按浮点数比较；列表按 `,` / `;` 拆分后逐项比较；字符串转小写、去掉空白和标点后比较。

## 写进简历前

- 样本小于 100 时，看 `report.md` 里的 95% 置信区间和 McNemar p 值；p ≥ 0.05 时只能写"有提升趋势"，不能写"显著提升"
- 注明模型、题目子集（如 GAIA text 50 题，seed=42）、`max_turns` 和上下文窗口
- 浏览器靠 `eval/mcp.gaia.json` 里的 Playwright MCP，需要本机装好 Node.js；`--no-mcp` 时文本题基本只能靠模型自身知识
