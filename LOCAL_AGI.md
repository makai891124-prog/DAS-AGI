# 本地化 AGI 系统设计文档 (Localized DAS-AGI)

> 在 DAS-AGI 项目基础上，依据科学文献定义的 AGI 核心能力，构建完全本地化（零云端依赖）的通用人工智能认知系统。
> 实现: das_agi/local_agi.py ｜ 入口: run_local_agi.py ｜ 验证: das_agi/local_validate.py

---

## 一、目标与「本地化」的三层含义

1. **部署本地**：不调用 DeepSeek API / Wikipedia / Ollama 等任何外部服务，全部认知计算在本机完成；
2. **依赖本地**：仅依赖 numpy + Python 标准库（不依赖 sklearn 等机器学习框架）；
3. **状态本地**：全部状态（概念/记忆/技能/信念/因果/元认知/动机/情感）可持久化到 JSON，跨会话恢复后保持身份同一性；固定随机种子保证完全可复现。

## 二、AGI 核心能力的科学定义（文献依据）

| 文献 | 贡献 |
|------|------|
| Legg & Hutter (2007) Universal Intelligence | 通用智能的操作定义：在广泛环境中实现目标的能力 |
| Adams et al. (2012) Mapping the Landscape of Human-Level AGI | AGI 能力清单：感知、注意、记忆、学习、推理、规划、交流、行动、元认知、动机、情感、创造力、社会智能 |
| Morris et al. (2023) Levels of AGI (Google DeepMind) | 能力 × 自主性 × 通用性的分级框架，把自主与泛化纳入 AGI 判据 |
| Newell (1990) Unified Theories of Cognition | 统一认知架构：记忆+学习+问题求解的整合循环 |
| Tulving (1972) | 记忆二分：语义记忆（知识）与情景记忆（经历） |
| Miller (1956) | 工作记忆容量 7±2 |
| Flavell (1979) | 元认知：对自身认知过程的监控与调节 |
| Boden (1990) | 创造力：探索/组合型创造力与新颖度评价 |
| Fikes & Nilsson (1971) STRIPS | 目标导向规划的经典形式化 |

## 三、能力 → 模块 → DAS 公理 映射表

| AGI 核心能力 | 本地实现模块 | 本地化机制 | DAS 公理/定理 |
|-------------|-------------|-----------|--------------|
| 感知 Perception | LocalPerception | 中英文分词、数字/日期实体抽取、确定性局部嵌入 | — |
| 注意与工作记忆 | WorkingMemory | 容量 7±2、激活衰减、显著性加权焦点 | — |
| 语义记忆 | SemanticMemory | 概念空间 + 术语索引 + 关系图，词典重叠+向量混合检索 | 公理 I/II |
| 情景记忆 | EpisodicMemory | 时间戳+情感标记+向量召回（近因×显著×相似） | — |
| 程序记忆 | ProceduralMemory | 技能=代码+测试用例+奖励滑动平均 | 公理 I 对偶生成 |
| 学习 Learning | LocalAGI.learn_text | 在线概念生成（新颖度门控）、记忆扭结巩固 | 公理 I、推论 3.6 |
| 演绎推理 | BeliefBase 前向链 | 事实+规则 modus ponens 前向演绎 | 公理系统构造性 |
| 归纳推理 | BeliefBase.induce_rules | 共现泛化：X is P 与 X is Q 多次共现 → 规则 | — |
| 溯因推理 | CausalGraph + 对偶假设 | 因果图最优解释；无因果证据时用反题作候选假设 | 公理 I |
| 类比推理 | LocalReasoner.analogize | 向量算术 a:b=c:d + DAS 对偶推理 | 定理 3.12 Clifford 同构 |
| 规划与决策 | LocalPlanner | STRIPS 模板动作接地 + 状态空间 BFS + 计划模拟验证 | — |
| 行动与工具使用 | ToolRegistry | AST 白名单安全计算、沙箱代码执行、符号动作 | — |
| 交流 Communication | LocalCommunicator | 规则+嵌入意图识别、中文模板生成、风格权重随奖励自进化 | — |
| 元认知 | MetacognitionModule | 分域信心 EMA、最弱域评估、7 类可执行改进动作 | — |
| 动机 Motivation | MotivationSystem | 好奇/胜任/一致/成长四驱动力 + 目标选择多样化惩罚 | — |
| 情感 Affective | AffectSystem | valence/arousal 影响探索与表达风格 | — |
| 创造力 Creativity | CreativityModule | 对偶生成 + 双联想(bisociation) + 正交探索(novelty search) + 新颖度筛选 | 公理 I/II |
| 通用性 Generality | 结构生长 | 概念饱和触发正交维度扩展，能力基准覆盖 18 项任务 | 公理 II |
| 自主性 Autonomy | autonomous_cycle | 驱动力选目标、自生成任务、自我改进、状态持久化 | 全公理 |
| 自我进化 | _maybe_extend / run_improvement | 维度生长、感知窗口扩展、规则归纳、遗忘清理、阈值校准 | 公理 II、推论 3.6 |
| 模式学习 (跨越) | das_agi/spectral.py SpectralLearner | DAS 特征基 + OMP: 从示例发现交互结构 (如 x0 XOR x2), 留出集评估 | 谱完备性定理 |
| 自我建模 (跨越) | _discover_self_model | 从自身情景记忆学习行为成功模型 (意图 one-hot + 长度 + 显著性), 留出集评估 | 谱完备性定理 |

## 四、认知循环

每次 step(输入) 执行一个完整认知循环：

    输入 → 感知(分词/实体/嵌入) → 工作记忆(容量7±2,衰减)
         → 意图识别 → 推理/规划/行动(工具) → 结果奖励
         → 学习(概念/规则/技能/因果) → 情景记忆(情感标记)
         → 元认知(分域信心) → 动机/情感更新 → 中文应答

每 5 步记忆巩固；概念饱和且持续增长时按公理 II 扩展维度（上限 12）；
创造力在空间拥挤时主动开启新正交维度（新颖度≈1.0）。

## 五、完全本地化的保证

- 零网络：不导入 urllib.request / llm_bridge / local_llm / autonomous（验证套件显式断言未加载）；
- 零机器学习依赖：不导入 sklearn（嵌入器为纯 numpy 确定性哈希投影）；
- 确定性：md5 哈希（跨进程稳定）+ 固定种子随机矩阵，同种子初始化结果逐位一致；
- 计算表达式使用 AST 白名单。技能代码执行器不是安全沙箱，只能在隔离环境中运行可信输入；
- 可审计：JSONL 交互日志 + JSON 状态快照 + JSON 基准报告。

## 六、运行与验证

    python3 run_local_agi.py --demo                 # 演示会话（九类交互）
    python3 run_local_agi.py --benchmark            # 18 项能力基准（100%, S 级）
    python3 run_local_agi.py --session 20           # 自主运行 20 个认知循环
    python3 run_local_agi.py --session 20 --resume  # 断点恢复
    python3 run_local_agi.py --interactive          # 交互 REPL
    python3 -m das_agi.local_validate               # 32/32 验证套件
    python3 run_spectral_experiments.py             # 谱定理验证 + 对抗实验

验证结果：32/32 通过（18 项能力基准 + 持久化 + 确定性 + 零云端依赖
+ 5 项谱定理 + 对抗实验 + MDL 模式学习 + 自我建模与认识驱动闭环 + 对称发现），评级 S。

## 七、与五维进化引擎的关系（分层架构）

| 层 | 系统 | 周期 | 职责 |
|----|------|------|------|
| 认知层（本系统） | LocalAGI | 秒级 step | 感知-推理-规划-行动的完整认知循环，无云端依赖 |
| 进化层 | UnifiedEvolutionEngine | 分钟/小时级 tick | 知识/代码/推理/结构/论文五维长程进化 |

元认知评估出的最弱域会触发对应的本地改进动作（巩固记忆/归纳规则/提高规划深度/扩展感知窗口/校准新颖度阈值），即认知层的自我改进闭环；进化层负责更长的代码与论文进化。两层共享 DAS 数学核心（ConstructiveUniverse / SelfKnottingMemory / DASReasoner），公理一致。

## 八、谱理论层（跨越: 从容器到学习机制）

新增数学层 das_agi/spectral.py：DAS 三公理恰好递归构造方向群的特征基
（谱完备性定理），OMP 在此基上做稀疏学习。留出集对抗实验确认:
交互结构化（低谱阶）函数上 DAS 100% 推广而记忆/线性/哈希基线不高于
0.73; 密集函数上无优势（能力边界反例）。该层以 learn_pattern /
apply_pattern 工具与「模式发现」自主目标的形式接入认知层，使系统
在运行时获得启动时没有的新机制。详见 [谱学习实验](./LEAP_AGI.md)；
原工作区中的论文不随公开源码分发。

进一步：谱语言统一重述 16 条经典 AGI/数学/物理理论并落地 11 项机制
（MDL 选阶 = Solomonoff 上界、对称发现 = Noether、谱熵 = RG 临界性诊断、
认识驱动 = Friston 主动推理、不确定性原理 = 无免费午餐定律）。
详见 DAS_UNIFIED_THEORY.md。

