# Figure 1 brief（待确认）

## 1. 这是什么

论文的 Figure 1，NeurIPS 版式通栏（宽 396 pt，高约 165–180 pt），放在第 2 页顶部、引言之后。类型：side-by-side-contrast（主）加 worked-walkthrough（次）。子领域：audio（像语音识别一样的序列转写：频谱输入、CTC、语言模型），其次 science-engineering（生物信号）。

## 2. 组件（按阅读顺序；图中标签用英文）

**面板 (a) "Same signal, different use of context"**
- **sEMG spectrogram**（图片，由我从 test session 的原始数据生成，不编造）：一段 4 s 的对数功率谱，32 个电极，横轴是时间。下方是这一段真实的按键流，按真实时间戳对齐成刻度，其中包含一个纠错片段（打错的字母加 ⌫）。
- 三条用同一画法的 lane，画在频谱下方：
  - **TDS**（baseline）：一个 1 s 的实线窗口括号，加两个加宽后的虚线括号（2 s、4 s），标注 "21.5 / 21.0 / 22.1%"。
  - **Causal LSTM**：只指向过去的箭头，标注 "past only: 18.9%"。
  - **BiLSTM**（强调色）：2 s 窗口内的双向箭头，标注 "2 s: 13.2%"。
- 可选：右侧一个按比例画的小条形图，5 根条，分别是 TDS 1/2/4 s、Causal LSTM、BiLSTM 2 s 的 test CER（真实数据，按数值缩放）。

**面板 (b) "What the LM changes"**
- **Target**：同一段的真实按键流，纠错片段用浅色底标出。
- **greedy**：最终系统对这一段的真实 greedy 输出，错字标红。
- **+ LM**：同一模型加 LM 后的真实输出。普通输入里的一个错字被改对（✓）；纠错片段被"改正"成不含错字和 ⌫ 的样子（✗，按目标计算属于错误）。
- 底部一行真实汇总数字：普通输入的错误 523 → 207，纠错片段的错误 86 → 97（最终系统，test）。

**颜色**：TDS 橙、BiLSTM 蓝、Causal LSTM 紫，与论文另外三张数据图一致；红色只用于错误；其余为灰色。

## 3. 流程

- (a) 不画流程箭头，只画同一段信号上各编码器能用的上下文窗口和它们的 CER。
- (b) 自上而下：Target → greedy → + LM，逐字对齐。

## 4. 一个要点

同样的窗口，TDS 加宽也没用，BiLSTM 却好得多：差别在于会用上下文，而不是看得更多。LM 修得了拼写，修不了纠错。视线先落在 (a) 的蓝色 BiLSTM 与虚线 TDS 括号的对比上，再到 (b) 的红色 ✗。

## 5. 版式与风格

- 两块面板横排，加字母标题，(a) 约占 60% 宽。字体用 Times，与正文一致，标签 6.5–7 pt。
- 不用图例，颜色由 lane 标签直接说明；不用步骤编号。
- 参考图候选见 `exemplar_candidates.png`（11 张）。
- audio 领域的惯例（频谱或波形条，加对比 lane）照做。与惯例不同的是不画模型方框，因为要点是上下文窗口，而不是模型结构。

## 6. 待确认

- (a) 两块面板都要，还是只要 (a)（更小，约 120 pt 高）？
- (b) 样本用 test session 的真实片段，可以吗？片段由脚本按条件挑选：含一个纠错片段，且 LM 改对了一个普通错字。也可以改用 val session。
- (c) 位置在第 2 页顶部通栏，约 2.4 英寸高，正文需要相应压缩约 6–8 行（主要是 3.5 节），可以吗？

## 7. Caption 草稿

Figure 1: Context use, not context length. (a) A 4 s sEMG segment of the test session and the context each encoder may use. Widening the TDS receptive field from 1 s to 4 s leaves its test CER near 21%, a causal LSTM that sees only the past reaches 18.9%, and a BiLSTM with 2 s of bidirectional context reaches 13.2%. (b) The same segment decoded greedily and with the 6-gram LM: the LM corrects a misspelled word in ordinary typing but rewrites an error-correction episode, whose typo and backspace are part of the target.
