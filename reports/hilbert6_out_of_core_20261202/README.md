# 从希尔伯特第六问题到受限硬件智能系统

[中文 PDF](./hilbert6_out_of_core.pdf) · [TeX 源码](./hilbert6_out_of_core.tex) · [原始结果](./results.json)

阅读对象：Deng、Hani、Ma，[*Hilbert's sixth problem: derivation of fluid equations via Boltzmann's kinetic theory*](https://arxiv.org/abs/2503.01800v1)，用户提供的 **v1**。

本报告研究如何将“中间描述、关联控制、图切割和误差预算”的方法迁移到 M4 / 16 GiB 本地系统，重点是**外存训练与按需加载**。不把物理极限定理当作 AGI 的证明。报告区分原文结论、条件推导、合成实测和未验证假设，并独立核算 v1 可压缩情形的速度／温度矩定义。

## 本轮实际完成

- 只读合成权重分片，SHA-256 校验；同步加载、先淘汰再分配的有界缓存。
- LRU 与固定热点策略的 24 组轨迹，包含相同访问频率但不同访问顺序、热点切换等反例。
- 12 层合成残差网络的低秩训练：常驻完整激活 vs. 文件分片加载与分段重算；3 个种子各 3 次 SGD 更新。
- 8 项针对性测试，包括损坏／截断分片、缓存预算、中心差分和梯度／更新一致性。
- 原论文的方法迁移边界、硬件与 I/O 下界、真实 DASMind 接入点和阶段性验收标准。

权重总载荷 **6 MiB**，加载器权重载荷上限 **2 MiB**；前向、梯度和更新的最大绝对差均为 **0**。检查点激活计数由 13 降到 8，但训练更慢。完整结果和局限见报告。

## 不应从实验推出的结论

**这是小规模机制实验，不是已经完成的 LLM 外存运行时或 AGI。**

- 模型远小于 16 GiB 物理内存；2 MiB 只是应用权重缓存的人工预算，不是进程总内存。
- 文件已生成并校验，操作系统页缓存暖态／不受控。记录的是逻辑文件读取，不是物理 SSD 流量。
- 时延含 Python、读取、哈希和标量访问，不是 token 延迟。缓存策略的执行次序固定，时间排名不构成严谨性能优势结论。
- 没有量化、GPU、异步预取、多请求并发、真实 LLM 微调或通用能力评测。
- 没有修改现有 DASMind 内核，也没有重跑历史性能报告。
- 训练 loss 来自同一合成 batch，不能作为留出泛化指标。

## 复现

在本目录运行，Python 3.12.2 / NumPy 2.4.0 为本轮验证环境。只需要 NumPy，不必安装主项目的完整机器学习依赖。在新环境中可先安装 `numpy==2.4.0`；实验离线运行，不下载模型或语料。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m unittest discover -s . -p 'test_*.py' -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 streaming_audit.py --output results.json
python3 make_tables.py
tectonic -X compile hilbert6_out_of_core.tex
```

预期：8 项测试通过；实验打印 24 组轨迹、3 个训练种子、最大梯度差 0、缓存载荷峰值 2 MiB。新运行会覆盖本目录的结果和重建表格；保留已发表快照时，请先备份或使用单独的输出文件。计时不要求逐次一致。

Tectonic 需要中文字体与 TeX 资源；优先使用 macOS 的 Songti SC / PingFang SC，缺失时使用 Fandol。第一次构建可能联网下载**排版资源**，不上传报告内容；已缓存时可使用 `tectonic -X compile --only-cached hilbert6_out_of_core.tex`。实验临时分片在结束后自动删除，不清空系统缓存、不清理其他文件、不启动服务器。

### 文件

- [streaming_audit.py](./streaming_audit.py)：加载器、合成网络、实验与原始指标生成。
- [test_streaming_audit.py](./test_streaming_audit.py)：针对性测试。
- [results.json](./results.json)：逐访问时延、计数、训练比较、环境及脚本 SHA-256。
- [make_tables.py](./make_tables.py)：只从 JSON 生成报告表格。
- [generated/tables.tex](./generated/tables.tex)：自动生成的数值与表格宏。
- [hilbert6_out_of_core.tex](./hilbert6_out_of_core.tex)：原创报告正文，内含原始资料链接。

## 后续最小目标

保留常驻推理基线；为同一个真实小模型添加**精确流式后端**，先保证输出一致，再测整体内存与真实 I/O。容量、延迟、学习效果和通用性必须分别验收；不能以页缓存暖读或合成任务结果替代。

## 开源边界

本目录的原创代码与文档沿用仓库 [MIT License](../../LICENSE)。引用不改变原论文、依赖或模型的许可。只发布原创材料及有限实验结果；不包含原论文 PDF、真实模型权重、个人资料、会话、私有语料或既有运行历史。

基线源码为 [fe505ba6a7cc](https://github.com/makai891124-prog/DAS-AGI/tree/fe505ba6a7ccbbc9b8eea244ea3b600181333bbd)。本研究发布到 `research/hilbert6-out-of-core-20261202` 分支，不改变 `main`。
