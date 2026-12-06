# 论文初稿说明（2026-12-05）

论文仓库：`../paper`（main.tex、figures/、tables/），本地提交 d601bbd，未推送。图表由 `scripts/paper/make_assets.py` 在 lab 上从实验日志生成，跑完今晚的补充实验后重跑即可更新。

## 写作定位

| 项目 | 内容 |
|---|---|
| 主命题 | 序列编码器胜过 TDS，靠的是会用上下文，而不是看得更多；LM 在这个数据集上只是拼写先验，修不了纠错片段 |
| 论文类型 | 机制分析（解释一个已知现象：单被试上 RNN 明显优于 TDS） |
| 张力类型 | 未解释的现象：TDS 的 1 秒窗口已覆盖一次按键，提示又是随机单词，序列模型理应没有多少可利用的东西 |
| 核心观察 | 同样给 2 秒上下文，BiLSTM 比加宽感受野的 TDS 好 7.8 个点；把 TDS 感受野加宽到 4 秒也没用 |
| 标签（handle） | Context use, not context length（放进了标题） |
| 最接近的工作 | emg2qwerty 基线（Sivakumar et al. 2024）；往届最好的课程项目（单 seed，同一划分）。可核对的区别：多 seed、同等预算、明确推理条件，并用单因素干预检验每个解释 |

## 主张与证据强度

| 主张 | 证据 | 用词 |
|---|---|---|
| 双向序列模型优于 TDS 5–8 个点 | 表 1，3 seed，两种配方、两种解码；配对 bootstrap 区间不含 0 | outperform（最强一档） |
| 降低帧率几乎对所有编码器有效，纯 RNN/注意力受益最多 | 调参网格 28 组配对中 27 组（val、test 都是）；Conformer 150 epoch 干净对照 | 直接陈述 |
| 差距来自用上下文的方式，而非上下文长度 | 上下文扫描（3 seed）+ TDS 感受野 1/2/4 秒（2 seed） | "we find / therefore lies in" |
| LM 是拼写先验，纠错片段变差 | 21 个模型中 18 个；最终系统计数 | 直接陈述 |
| 整段编码下后验变模糊，beam 产生插入 | 2 个 run 的诊断 | "in the two ... decodes"（限定范围） |
| test session 频谱异常，与去高频有效相关 | 18 个 session 的频谱 | "suggest why"（相关，不说因果） |
| 可学习前端有效但机制不明 | 2 seed；滤波器分析、换回 STFT 失效 | 明确说"cannot attribute" |

## 检查结果

- `check_draft.py`（摘要、引言）：0 个错误，1 个警告。警告是短句占比 0.27（award 论文 90% ≤ 0.222），多出来的是要点列表的加粗引导句和引言里的转折句 "The size of this gap is puzzling."，属于有意保留的关键句。
- `check_figures.py`：0 个错误，0 个警告；两条提示（图 1 不在第 2 页、引言未引用图 1）：引言的要点已引用图 1；图放在第 3 页是因为课程模板单栏、正文前两页是引言和方法。
- 编译：8 页，无未定义引用。正文（到 Discussion 结束）在第 7 页约 40% 处结束，满足 7 页上限（贡献声明、AI 声明、参考文献不计），还有约半页余量。
- 数字核对：正文每个数字都对照日志核对过一遍，改正了三处（默认配方加 LM 时差距是 5.1 而不是 6–8；摘要里 21.0% 是 2 秒感受野的 TDS；前端增益变化有正有负）。

## 待补（红色 TODO）

1. A1：TDS 与 BiLSTM 在 62.5 Hz、150 epoch 的结果（3.2 节），BiLSTM 250 Hz、150 epoch（3.2 节）。
2. TDS 4 秒感受野的第二个 seed（3.3 节的 22.1%）。
3. B1：按录制日期去掉两个 session 的结果（3.5 节 "Recording day" 段和图 3c）。
4. 贡献声明和 AI 使用声明：需要你确认或修改，必须如实反映你自己的角色。

## 需要你决定的

- 标题是否接受（"Context Use, Not Context Length: Encoders and Language Priors for Single-User sEMG Typing"）。
- 摘要结尾与往届最好成绩（6.81%，单 seed）的比较是否保留。我们的区间 [5.4, 7.7] 覆盖 6.81，所以只写了 "below"，没有写 "outperforms"。

## 已写进 Limitations 的弱点

单被试、单 test session；开发期间 test 可见，1 kHz 那半个网格是看过结果后加的，改变了 4 个编码器的选择；网格维度是在看到 BiLSTM 的效果后定的，TDS 自身的宽度和深度没调；扫描只有 75 epoch、2 seed；可学习前端的机制未解释；没被 val 选中的集成平均方式在 test 上是 6.3%。
