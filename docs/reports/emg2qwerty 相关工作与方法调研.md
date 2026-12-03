# 架构之外：五个变量左右 emg2qwerty 的 CER

本项目的设定（被试 89335547、课程固定的 16/1/1 session 划分、随机初始化训练、CTC 损失、CER 评测）在已发表文献中几乎找不到可以直接对标的数字。Meta 原论文里最接近的，是 8 名留出用户平均的 **Personalized (random-init) TDS：greedy test CER 15.38 ± 5.88%，接 6-gram 字符 LM 做 beam search 后为 9.55 ± 5.16%**。2025–2026 年的学术后续工作（SplashNet、Mehlman et al.、NHN、EMNLP 2026 的 CNN–Conformer、Typing Matters）都瞄准 100 名用户的跨用户与个性化基准，把 generic beam CER 从 51.78% 降到 **19.94%**，把个性化 beam CER 从 6.95% 降到 **3.43%**；这些数字依赖多用户预训练，不能与单被试从零训练直接比较。往届 UCLA C147/C247（Winter 2025 与 Winter 2026，约 23 份可读报告）几乎都在重复同一个模板：TDS 对比 BiLSTM、BiGRU 与 CNN+RNN，再加单调的通道、数据量与采样率曲线。这些项目的典型最佳 greedy test CER 为 **13%–18%**，greedy 最好约 **11.2%**；历届最好的两个数字 **6.81% 与 7.74%**，都来自仓库自带的 backspace-aware beam search 加 6-gram 字符 LM。综合五类来源，除编码器之外，还有五个变量同样左右 CER，而往届项目大多没有控制它们：解码器（单被试上 LM 带来约 22%–43% 的相对降幅）；输出帧率（2× 时间降采样让 BiLSTM 从 17.14% 降到 13.12%，降得过头则让 CTC 无解）；增广强度（关掉 SpecAugment 让 test CER 从 13.59% 降到 11.89%）；前端与逐 session 归一化；以及整段与分窗两种测试协议（纯 Transformer 在整段测试上 CER 可达 100%）。尚未被回答的问题集中在序列 sEMG 解码的带宽效应、可学习电极选择、"放置多样性还是录制时长"的学习曲线、CTC 发射延迟和多 seed 方差上，这些正是 Creativity 与 Insight（合计 14 分）最能拉开差距的地方。最需要避开的禁区是 Meta 发布的 `generic.ckpt`：本地核对确认，课程的 val session（2021-06-04-1622862148）和 test session（2021-06-02-1622682789）都在它的训练集里，在它上面微调就等于在测试集上训练。

## 四把尺子：同一个 CER 在不同协议下相差数倍

### Meta 的两个官方基准与最接近的参照点

Meta 的 emg2qwerty 论文（NeurIPS 2024 Datasets & Benchmarks）定义了两个基准 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))。generic 基准用约 100 名用户训练一个模型，在 8 名完全未见过的用户上测试。personalized 基准为这 8 人各训练一个模型：每人留 2 个 val session 和 2 个 test session，其余 session 用于训练，初始化可以是随机权重，也可以是 generic 权重。

论文唯一的定量结果表是 Table 3，报告 8 人的均值 ± 标准差。**这里的 ± 反映的是用户之间的差异，不是随机种子方差。** 下表摘录其中的 test CER ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))：

| 模型 | greedy test CER | LM test CER |
|---|---|---|
| generic | 55.38% | 51.78% |
| personalized random-init | 15.38%（val 15.65%） | 9.55%（val 11.03%） |
| personalized（从 generic 微调） | 11.28% | 6.95% |

最好的单个用户在"微调加 LM"下达到 3.16%。作者认为，CER 降到约 10% 以下，模型才开始可用。表中"No LM"一列在仓库里对应 `decoder=ctc_greedy` ([emg2qwerty README](https://github.com/facebookresearch/emg2qwerty))。Meta 此后没有更新过任何 emg2qwerty 数字；仓库已于 2026 年 8 月 1 日归档为只读，Table 3 仍是唯一的官方基准 ([emg2qwerty GitHub](https://github.com/facebookresearch/emg2qwerty))。

与本项目最接近的是 personalized random-init，但两者至少有四处差异 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3); [user0.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/user/user0.yaml))：

| 差异 | 论文 | 本课程 |
|---|---|---|
| 训练轮数 | 150 个 epoch | baseline 约 40 个 |
| 每位用户的训练 session 数 | N − 4（如 user0 只有 10 个） | 16 个 |
| val / test session 数 | 各 2 个 | 各 1 个 |
| 结果形式 | 8 人平均，用户间标准差约 6 个百分点 | 单个被试 |

课程的 16/1/1 划分也不属于官方基准。官方仓库里并没有 `single_user.yaml`，这个文件是课程仓库新增的 ([course single_user.yaml](https://github.com/Calvin-Pang/emg2qwerty/blob/main/config/user/single_user.yaml))。

更关键的是，**89335547 不是 8 名留出用户之一，而是 generic 训练池的成员**。它的 18 个 session 中，有 16 个在 `generic.yaml` 的 train 块，2 个在 val 块 ([generic.yaml](https://github.com/facebookresearch/emg2qwerty/blob/main/config/user/generic.yaml))。划分脚本会在没有 quality-check 标签的用户中，按 session 数优先挑选留出用户 ([generate_splits.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/scripts/generate_splits.py))。本被试拥有全数据集最多的 18 个 session，却没有被选中，最可能的解释是它带有 quality-check 标签。这一推断可以在 `metadata.csv` 中核实；若属实，它可能本来就是一个偏难的被试。

### 学术后续工作的成绩全部建立在百人预训练之上

2025–2026 年的学术后续工作都沿用官方 8 名留出用户的 test session，并分别报告 greedy 与 6-gram beam 两种结果。下表汇总可核实的数字（CER %；参数量取自各论文，其中 TDS 的参数量取自 SplashNet 的统计）：

| 系统 | 前端 / 编码器 | 参数 | Generic greedy | Generic beam | 个性化 greedy | 个性化 beam |
|---|---|---|---|---|---|---|
| [TDS baseline](https://arxiv.org/html/2410.20081v3) | 对数频谱 + rotation-invariant MLP + TDS | 5.29M | 55.38 | 51.78 | 11.28（random-init 15.38） | 6.95（random-init 9.55） |
| [SplashNet](https://arxiv.org/html/2506.12356v2) | 6 频带 + RTN + ACM + split-and-share TDS | 2.58M | 44.78 | 35.67 | 12.39 | 5.51 |
| [Transformer Large](https://arxiv.org/html/2507.22094v1) | 原始波形卷积 + 因果 Transformer | 109M | 30.5 | — | 6.8 | — |
| [NHN](https://arxiv.org/html/2610.07713) | 原始波形 + 因果白化 + 多时间尺度编码器 | 0.88M | 38.62 | 28.75 | 9.41 | 3.83 |
| [CNN–Conformer](https://aclanthology.org/2026.emnlp-main.598.pdf) | 多尺度卷积 + split-and-share Conformer + 键盘状态辅助损失 | 9.8M | 29.58 | **19.94** | 6.45 | **3.43** |
| [Typing Matters](https://arxiv.org/html/2611.18464) | 池化频谱 + 运行归一化 + 因果 Mamba | 8.06M（另加 8.18M LM） | 36.69 | 25.13（自训打字 LM） | — | — |

这张表不适合用来选 SOTA：EMNLP 2026、NHN 与 Typing Matters 几乎同时发布，彼此没有做过对比。它真正说明的有两点。第一，所有进步都建立在约 100 名用户的预训练之上。第二，各论文使用的 LM 并不统一：Typing Matters 的 25.13% 用的是自己训练的打字 LM，而不是 6-gram；Mehlman et al. 从未提及 LM，后续论文把其数字当作 greedy 结果 ([Durgam et al. 2026](https://arxiv.org/html/2611.18464); [Wang, Shu & Koike 2026](https://aclanthology.org/2026.emnlp-main.598.pdf))。

### 非标准协议与课程自己的尺子

另一些更亮眼的数字来自非标准协议，必须排除在比较之外。MyoText 的 5.4% 依赖用真实按键时间戳切出的 ±1 s 片段（即 oracle 切分），只覆盖 30 名用户，还把 CER 误定义为"1 减准确率" ([Roy Chowdhury et al. 2026](https://arxiv.org/html/2601.03098))。EMG-FM-Bench 的 19.7%（Chronos-2-B）来自同一批被试内部按时间切块的同分布划分 ([Wu et al. 2026](https://arxiv.org/html/2610.06450))。Typing Reinvented 源自 CMU 的课程项目，其中同一个 Conformer 的 generic CER，在 4 s 滑窗的 online 评测下是 20.34%，在整段 offline 评测下却是 43.21%。**仅仅是评测方式不同，CER 就翻了一倍** ([Lee et al. 2025](https://arxiv.org/html/2511.18213))。

课程自己的尺子同样需要校准。Fall 2026 的项目说明称，baseline 在 Colab 上训练 40 个 epoch 约需 1 小时，val CER 约 30% ([Fall 2026 Handout #18](<../final_project (1).pdf>))。但往届学生实测的 TDS 更好：40 epoch 时 val CER 普遍为 22%–26%，150 epoch 时约为 val 19%、test 22% ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md); [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt))。课程的 test 只有 1 个 session，数据集里每个 session 平均 18.0 分钟。因此 test CER 就是这一个 session 上的单个数字，没有用户间的平均；往届也没有任何团队报告过 seed 方差。

最后要弄清 CER 衡量的是什么。本地核对代码可知，CER 等于预测序列与参考序列之间的 Levenshtein 编辑数（S + D + I），除以参考序列的长度 ([metrics.py](https://github.com/facebookresearch/emg2qwerty/blob/main/emg2qwerty/metrics.py); [data.py](https://github.com/facebookresearch/emg2qwerty/blob/main/emg2qwerty/data.py); [charset.py](https://github.com/facebookresearch/emg2qwerty/blob/main/emg2qwerty/charset.py))。参考序列来自键盘记录器，而不是提示文本；退格（⌫）与 Shift（⇧）都是独立的 token，退格从来不会被"执行"。**因此，模型必须原样转写被试的错字与更正过程，任何把输出"改通顺"的后处理都可能抬高 CER。**

仓库默认的 beam 解码器参数为 beam 50、LM 权重 2.0、插入奖励 2.0 ([ctc_beam.yaml](https://github.com/facebookresearch/emg2qwerty/blob/main/config/decoder/ctc_beam.yaml))，论文没有报告这些值。它处理退格时遵循一条明确的不变量：一段"打错再删掉"的序列，与直接打对的序列获得相同的 LM 总分。具体做法是，删除时解码器把被删字符得到的 LM 分和插入奖励一并退回 ([decoder.py](https://github.com/facebookresearch/emg2qwerty/blob/main/emg2qwerty/decoder.py))。

## 学术前沿把跨用户 CER 压低六成：前端、归一化和 LM 与编码器同等重要

### Meta 的 baseline 只给结论、不给消融

Meta 的 baseline 是一条标准的 ASR 式流水线 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))。输入端，每个电极通道提取 33 个对数频谱特征，窗长 32 ms、步长 8 ms，即 125 Hz 帧率。网络首层是 2D BatchNorm；每只手环接一个 rotation-invariant MLP，它对电极做 −1/0/+1 旋转后取平均，把 528 维映射到 384 维；随后是 4 个核宽 32 帧的 TDS 卷积块，感受野 1 s；最后接 CTC。训练使用 Adam，共 150 epoch，前 10 epoch 线性 warm-up，之后 cosine 退火。增广有三种：SpecAugment（最多 3 个不超过 200 ms 的时间掩码，加 2 个不超过 4 bin 的频率掩码）、±1 电极的 band rotation，以及左右手之间 0–60 ms 的时间抖动。

**论文对这些设计只给定性陈述，没有任何消融数字** ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))。频谱特征优于整流时域信号、SpecAugment 带来小而稳定的提升、1 s 感受野很重要、CTC 优于交叉熵——这些都只有文字结论。通道数、采样率、每用户数据量、模型大小、错误类型和打字速度，则完全没有实验。论文自己列出的后续方向是域适应、自监督、端到端序列学习、可微 LM 与无监督 spike sorting。这意味着课程列出的每个可选方向，在 Meta 那里都没有基线。任何受控结果相对原论文都是新证据，但也必须自建同一划分、同一解码器下的内部对照。

### CTRL-labs 与 emg2pose 给出规模与架构的参照

同一硬件家族上的两篇 Meta 工作提供了参照。CTRL-labs 的 Nature 2025 论文用 6,527 名参与者训练手写解码器 ([Kaifosh et al. 2025](https://www.nature.com/articles/s41586-025-09255-w))。它的输入是 MPF（多变量功率频率）特征，分 6 个频带，覆盖到 1 kHz，输出帧率 50 Hz；网络是 rotation-invariant 全连接层接 15 层因果 Conformer，用 CTC 加 FastEmit 正则训练，greedy 解码；增广同样是 SpecAugment 加 ±1 旋转。

这篇论文有几个关键结论 ([Kaifosh et al. 2025](https://www.nature.com/articles/s41586-025-09255-w))。离线性能随参数量与数据量都呈幂律变化。**20 分钟的个性化数据让中位性能提升 16%**；对只用 25 名参与者预训练的模型，这 20 分钟相当于额外 14,000 分钟的他人数据。用另一名参与者的数据做个性化，只在 7% 的配对中有效，平均反而变差 8.86%。在手势任务上，98% 的参与者用自己数据训练的单人模型，优于其他所有单人模型。

emg2pose 中最好的基线 vemg2pose，是 TDS 特征器（把 2 kHz 降到 50 Hz）加两层 512 维 LSTM；BERT 式 Transformer 与它相当或略差，在未见用户上为 12.5° 对 12.2° ([Salter et al. 2024](https://arxiv.org/html/2412.02725))。

可以看出，Meta 在手势（约 4,900 人）、手腕（162 人）和 emg2pose（158 人）任务上都用卷积或 MPF 前端接 LSTM，只在数千人规模的手写文本任务上才用 Conformer。另外，单人模型跨人泛化很差，个性化收益又随预训练规模增大而缩小。这两点提醒单被试项目：不要指望从小规模的跨用户数据中获得大幅迁移。

### 前端相同时，编码器之间的差距大幅缩小

在 emg2qwerty 上，最有信息量的架构证据来自 Mehlman et al. 的受控实验 ([Mehlman et al. 2025](https://arxiv.org/html/2507.22094v1))。参数量相当时，因果 Transformer（5.4M）的 generic CER 为 35.2%，远好于 TDS 的约 55.6%。扩展到 109M 参数后降到 30.5%；再蒸馏回 2.2M 参数，仍有 31.9%。

但他们的"前端 × 编码器"消融揭示了一个混杂因素：

| 编码器 | 原始波形卷积前端 | 频谱 + MLP 前端 |
|---|---|---|
| TDS | 45.84% | 56.78% |
| Transformer | 36.96% | 45.15% |

换成可学习前端值 8–11 个点，换编码器值 9–12 个点，两者是同一量级。一个 10 层单向 LSTM（5.3M）在原始波形前端下为 45.96%，与 TDS 打平。作者认为，LSTM 相对 baseline 的优势很可能主要来自前端 ([Mehlman et al. 2025](https://arxiv.org/html/2507.22094v1))。

其他编码器的结果同样亮眼，但也同样夹带了前端变化。EMNLP 2026 的 CNN–Conformer 单独使用时，generic 为 33.40%（greedy）与 24.14%（beam）；叠加多尺度卷积、左右手共享权重（split-and-share）和键盘状态辅助损失后，为 29.58% 与 19.94% ([Wang, Shu & Koike 2026](https://aclanthology.org/2026.emnlp-main.598.pdf))。Typing Matters 的零前瞻因果 Mamba（一种选择性状态空间模型）greedy 为 36.69% ([Durgam et al. 2026](https://arxiv.org/html/2611.18464))。NHN 只用 0.88M 参数，就达到 38.62% 与 28.75% ([Wang et al. 2026, NHN](https://arxiv.org/html/2610.07713))。

由此可以得出三条结论。第一，前端相同时，循环网络与 TDS 不相上下，并不明显更优。第二，前端与编码器必须分开控制，否则架构对比会被混杂。第三，**这些强系统的输出帧率几乎都在 50–100 Hz**（Mehlman、EMNLP 与 NHN 约 100 Hz，Meta 的 MPF 与 emg2pose 为 50 Hz），都低于 baseline 的 125 Hz。

### 逐 session 归一化是最一致的信号，增广收益取决于偏移

归一化是 2025–2026 年最一致的信号：三个独立团队都把依赖训练集统计量的 BatchNorm，换成了逐 session 的因果统计。

SplashNet 的 Rolling Time Normalization 对每个特征做累积 z-score，在 1 s warm-up 后冻结。它是 SplashNet 消融中最大的单项 zero-shot 增益：**greedy 从 52.27% 降到 46.07%，beam 从 47.18% 降到 39.15%**。在同一用户的微调设定里，它也有小而显著的收益：beam 从 6.92% 降到 6.63%，p = .028 ([Hadidi et al. 2025](https://arxiv.org/html/2506.12356v2))。Typing Matters 在整段 session 上持续携带运行均值与方差；如果每 4 s 重置一次归一化器，CER 会上升 5.19 个点 ([Durgam et al. 2026](https://arxiv.org/abs/2611.18464))。NHN 则用因果部分白化做测量适配 ([Wang et al. 2026, NHN](https://arxiv.org/html/2610.07713))。在植入式语音脑机接口中，滚动 z-score 同样显著改善了性能 ([Willett et al. 2023](https://www.nature.com/articles/s41586-023-06377-x))。

增广的效果则高度依赖训练与测试之间的偏移。SplashNet 的激进通道掩码（ACM）让 zero-shot beam 从 47.18% 降到 42.62%，却让微调结果从 6.92% 变差到 7.45%；作者的解释是，微调后的模型更依赖用户特有的高阶相关 ([Hadidi et al. 2025](https://arxiv.org/html/2506.12356v2))。Mehlman et al. 的 Transformer 从时间掩码获益约 3 个点，从通道旋转增广几乎没有获益 ([Mehlman et al. 2025](https://arxiv.org/html/2507.22094v1))。SplashNet 还发现，把 33 个频率 bin 压缩成 6 个频带并不损失精度，只是节省了计算 ([Hadidi et al. 2025](https://arxiv.org/html/2506.12356v2))。这是设计采样率实验时的重要先验。

### 语言模型应当建模"打字"，而不是"英语"

语言模型已经从附加步骤变成了主要研究方向。6-gram beam 在 zero-shot 上降低 4–10 个点，在微调后降低约 40%–60%：TDS 从 11.28% 降到 6.95%，NHN 从 9.41% 降到 3.83% ([Wang et al. 2026, NHN](https://arxiv.org/html/2610.07713); [Wang, Shu & Koike 2026](https://aclanthology.org/2026.emnlp-main.598.pdf))。

LM 还会改变架构排名 ([Hadidi et al. 2025](https://arxiv.org/html/2506.12356v2))。微调后的 SplashNet 在 greedy 下比 TDS 差（约 12.1%–13.2% 对 11.28%），在 beam 下却更好（5.51% 对 6.95%）。在 zero-shot greedy 下，双手联合编码器胜过左右分开的编码器（43.80% 对 45.26%）。作者认为，联合编码器学到了更强的跨手"隐式 LM"，而这部分优势在加入 6-gram 后变得多余。

Typing Matters 用同一编码器、同一搜索方式比较了不同的 LM 训练数据 ([Durgam et al. 2026](https://arxiv.org/html/2611.18464))：

| LM 训练数据 | CER |
|---|---|
| 普通文本 | 33.62% |
| 真实按键记录 | 34.91% |
| 随机注入错字和退格 | 28.46% |
| 按拟合自真实打字数据的错误模型，把 WikiText 改写成含错字与退格的按键流 | **25.13%** |

EMNLP 2026 把 beam 的 top-10 候选交给 LoRA 微调过的 Qwen3.5-9B 重写。在分窗协议下，generic 从 22.56% 降到 19.65%，个性化从 3.42% 降到 2.01%。但未微调的 LLM 与 Flan-T5 几乎没有帮助，而且 beam 搜索本身每个 4 s 窗口就要约 1.5 s ([Wang, Shu & Koike 2026](https://aclanthology.org/2026.emnlp-main.598.pdf))。

结合上一节核实的 CER 定义与解码器不变量，这些结果有清晰的机制解释。参考序列保留了错字和退格；仓库解码器让"打错再删"在 LM 上不付代价，却无法提供"何时会打错、何时会删"的任何先验。此外，错字字符在退格到来之前，要先承受 LM 的罚分，可能在 beam 中被提前剪掉（推断）。

相比之下，自监督与基础模型在 emg2qwerty 上的证据既少，又多用非标准协议。MyoCodec 的编解码 token 在"已见被试"上优于对数频谱（beam 12.74% 对 16.86%），在未见被试上差距很小（45.77% 对 48.57%）([Lee et al. 2026, MyoCodec](https://arxiv.org/html/2609.36687))。在单被试、低数据的场景下，目前尚无任何正面证据。

## 往届三十余队重复同一模板，前两名都靠 LM 解码

### 往届足迹与评分标准

这个作业在 GitHub 上留下了可观的足迹。Winter 2025 由 Prof. J.C. Kao 授课，课程仓库为 joe-lin-tech/emg2qwerty，有 43 个 fork；Winter 2026 同样由 Prof. Kao 授课，课程仓库为 Calvin-Pang/emg2qwerty，当季约 59 个 fork。两季合计约 100 个 fork，其中约 23 份报告可在 GitHub 上直接阅读，约 35 个仓库给出了可用结果 ([joe-lin-tech forks](https://api.github.com/repos/joe-lin-tech/emg2qwerty/forks?per_page=100); [Calvin-Pang forks](https://api.github.com/repos/Calvin-Pang/emg2qwerty/forks?per_page=100))。

Winter 2026 的评分标准与本季完全相同：Creativity 7、Insight 7、Performance 6、Write-up 4，正文不超过 7 页，使用 NeurIPS 2024 模板。它还把"比较 CNN、RNN 与 RNN + CNN"列为 Creativity 的示例 ([W26 guideline](https://github.com/idkac/emg2qwerty/blob/main/26W_ECE147_247_FinalProject.pdf))。本季改由 Prof. Suhas Diggavi 授课。说明文件强调，实验与洞见的质量比评估了多少模型更重要，并允许在本被试之外探索其他被试或整个数据集 ([Fall 2026 Handout #18](<../final_project (1).pdf>))。换言之，评分者很可能已经见过大量"RNN + 通道 + 数据 + 采样率"式的项目。

出于学术诚信，本调研刻意排除了 2026 年 10–12 月新建、疑似本季同学的约 30 个仓库，团队也应避免参考它们。

### 典型做法与公开最好成绩

往届最常见的项目形态是：TDS baseline 对比 BiLSTM、BiGRU 与 CNN+RNN 混合（多数再加一个 Transformer），加上单调的通道、数据量与采样率曲线，再加一两种高斯噪声或幅值增广。学生复现的 TDS 一般在 test 22%–25%（greedy），典型最佳模型在 13%–18%。双向 RNN（通常接在 1D-CNN 或 TDS 前端之后）在多数团队胜出，单向 RNN 的成绩接近 baseline。纯 Transformer 常在整段测试上失败，Conformer 只在少数团队胜出 ([samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty); [KianBaghai](https://github.com/KianBaghai/emg2qwerty/blob/main/ECE_C147A_Final_Project.pdf); [nickjcsmith](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf); [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf))。

下表是公开可查的最好结果。它们全部基于课程的 16/1/1 划分，但 epoch 数、测试方式与 seed 各不相同，而且都是单次运行：

| 团队（学期） | Test CER | Val CER | 解码 | 关键配方 |
|---|---|---|---|---|
| [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)（W26） | **6.81** | 7.33 | beam 50 + 6-gram LM | BiGRU、dropout 0.5、关闭 SpecAugment、hop 48（41.7 Hz）、16k 样本窗、150 epoch |
| [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)（W26） | 6.94 | 6.72 | beam 50 + 6-gram LM | 原始波形 CNN + BiGRU |
| [kexin0712](https://github.com/kexin0712/emg2qwerty-project)（W26） | **7.74** | 9.24 | beam + 6-gram LM | BiLSTM、2× 降采样、减弱 SpecAugment、噪声与时间衰减增广 |
| [cweihan01](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf)（W26） | **11.15** | 11.74 | greedy | CNN + BiGRU、2× 降采样、150 epoch |
| [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)（W26） | 11.48 | 9.93 | greedy | 原始波形 CNN + BiGRU、120 epoch |
| [Dan7HE](https://github.com/Dan7HE/247/blob/main/cs247_final_project.pdf)（W26） | 11.80 | 9.70 | beam（greedy 为 15.06） | CNN + 残差 BiLSTM |
| [JimmyHou123](https://github.com/JimmyHou123/emg2qwerty/blob/main/ECE_C147_Final_Project.pdf)（2025，学期未注明） | 11.80 | 12.27 | greedy | BiLSTM + 2 kHz→1 kHz→2 kHz 重采样噪声 + 随机裁剪、150 epoch |
| [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)（W26） | 11.89 | 11.87 | greedy | BiGRU、关闭 SpecAugment |
| [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty)（W26） | 13.12 | — | 未注明 | BiLSTM、2× 降采样、40 epoch |
| [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf)（W26） | 13.40 | 12.25 | 未注明 | Conformer + 高斯噪声、150 epoch |
| [HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md)（W25） | 14.74 | 13.33 | greedy | Conformer、4000 样本窗 |

### 前几名的配方几乎都在架构之外

排名靠前的配方高度一致，而且几乎都落在"架构之外"。第一名 mingwen1022 的路径最能说明问题 ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a))。同一个 BiGRU，关掉 SpecAugment 后 test CER 从 13.59% 降到 11.89%。他们的帧率扫描中，BiLSTM 从 125 Hz 降到 62.5 Hz 时，test 从 20.08% 降到 16.99%。再接上 beam 50 加 6-gram LM，就降到了 6.81%。

**单被试上，LM 带来 22%–43% 的相对降幅**：Dan7HE 从 15.06% 降到 11.80%，mingwen1022 的 BiGRU 从 11.89% 降到 6.81%。这与 Meta random-init 的 38% 相符 ([Dan7HE](https://github.com/Dan7HE/247/blob/main/cs247_final_project.pdf); [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))。时间降采样同样稳定有效：BiLSTM 在 2× 下从 17.14% 降到 13.12%，在 4× 下又回升到 16.81%；CNN+BiGRU 在 2× 下从 17.44% 降到 14.57% ([samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty); [cweihan01](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf))。

还有一个容易被忽略的对照。mingwen1022 的原始波形 CNN + BiGRU（greedy 11.48%，beam 6.94%）与频谱 BiGRU（11.89%，6.81%）几乎打平；而在多用户 generic 设定下，可学习前端值约 10 个点 ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [Mehlman et al. 2025](https://arxiv.org/html/2507.22094v1))。这提示可学习前端的收益主要来自跨用户不变性，在单被试上未必存在。由于两组结果都是单 seed，epoch 数也不同，这只是一个待检验的假设。

下表对照了往届各方向的常见程度：

| 方向 | 往届出现情况 | 代表性结果 |
|---|---|---|
| TDS vs BiLSTM/BiGRU vs CNN+RNN | 几乎每队 | 双向 RNN 多数胜出，典型 test 13–18%（greedy） |
| 纯 Transformer / Conformer | 多数队尝试 | Transformer 常在整段测试中失败；Conformer 偶有胜出（13.40%） |
| 单调的通道、数据、采样率曲线 | 多数队 | 都单调变差；每只手环 4 个电极或不超过 4 个 session 时崩溃 |
| 高斯噪声、幅值缩放增广 | 常见 | 小幅收益或无效（[alicehjjung](https://github.com/alicehjjung/emg2qwerty/blob/main/C147_247A_Final_Report.pdf)：17.86% → 16.72%） |
| 时间降采样（帧率） | 数队 | 2× 最优，降过头会让 CTC 无解 |
| LM beam 解码 | 约 5 队，其中 3 队有结果 | 6.81%、7.74%、11.80% |
| 原始波形前端 | 2 队 | 11.48%（greedy），与频谱前端打平 |
| 因果或短窗实时解码 | 1–2 队 | 300 ms 窗下 test 45.0%，同条件 baseline 为 58.7%（[tt219493](https://github.com/tt219493/emg2qwerty/blob/main/report.pdf)） |
| 电极几何感知 CNN、多尺度 TDS | 各 1 队 | 33.89% → 24.39%（[zberman1234](https://github.com/zberman1234/emg2qwerty/blob/main/Report.pdf)）；20.79% → 15.25%（[agustincosta](https://github.com/agustincosta/emg2qwerty/blob/main/report/report.pdf)） |
| 可学习通道选择、负延迟预测 | 只有代码 | 无公开结果（[EvanGarcia25](https://github.com/EvanGarcia25/emg_classification)；[Nick-Abuzalaf](https://github.com/Nick-Abuzalaf/ECE_C247_emg2qwerty)） |
| 跨用户、多被试 | 1 队 | 未见用户上 71.06%（[varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction)） |
| 多 seed 方差、泄漏审查、generic 微调、延迟分析 | 0 队 | — |

### 反复出现的陷阱，与"采样率曲线"里的三个变量

往届暴露的问题同样高度一致，可以归纳为四个坑。

第一个坑是整段测试。LLeon360 的 Transformer 在未切分的 test session 上 CER 为 100%，只能改报切窗结果；lesssslieeee7777-boop 的 Transformer 即使分块评测仍是 100% ([LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf); [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt))。

第二个坑是 val 与 test 背离。mingwen1022 的 BiGRU 在 150 epoch 时 val 为 16.26%，test 却是 53.90%；另一队的 GRU val 22.35%、test 52.58%；yoyo-xyy 的 Transformer val 14.86%、test 40.80% ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt); [yoyo-xyy](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf))。

第三个坑是 CTC 的全 blank 阶段。有的团队 val CER 在前 9–16 个 epoch 一直停在 100%；BiLSTM 在只有 4 个或 2 个训练 session 时，始终停在约 100% ([yoyo-xyy](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf); [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a))。

第四个坑是预算与报告。有团队把不同 epoch 预算的结果混在一起比较，有团队把 40 epoch 的 val CER 写成了 test CER，还有报告中的 13.54% 无法从留存产物复现，可复现的是 16.30% ([dsaran-7](https://github.com/dsaran-7/emg2qwerty-aug); [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf); [JustinFCalderon](https://github.com/JustinFCalderon/semg-keystroke-decoding))。

本调研通读了 23 份报告并做了全文检索，没有发现任何团队报告 seed 方差或置信区间、讨论数据泄漏、在 generic 检查点上微调，或给出延迟的定量分析。唯一提到 generic 模型的报告，只是引用它在未见用户上超过 50% 的 CER 作为研究动机 ([maitreyi03](https://github.com/maitreyi03/emg2qwerty/blob/main/247A_Project_Report.pdf))。

还有一个往届普遍没有意识到的混杂：所谓"采样率曲线"，同时改变了信号带宽（Nyquist 频率）、STFT 的时频分辨率和 CTC 的输出帧率三个变量。06huange 把原始信号降到 250 Hz 后 CER 约 96%，原因是输出序列比标签序列还短，CTC 无解，而不是信息丢失 ([06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf))。TravisHaa 与 varunagarwal004 在 1 kHz 下的退化，同样混入了窗长与帧率的变化 ([TravisHaa](https://github.com/TravisHaa/C147EMG2QWERTY/blob/main/Report.pdf); [varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction))。

如果只改 hop，帧率扫描则呈 U 形：BiLSTM 在 250 Hz 帧率下最差（test 25.14%），62.5 Hz 最好（16.99%），31.25 Hz 略有回升（17.53%）([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a))。LLeon360 的 RoFormer 降到 50 Hz 也几乎无损 ([LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf))。W26 有一个仓库实现了统一开关，能同时缩放重采样、抖动、STFT 窗长与模型输入维度，但没有公开结果 ([idkac](https://github.com/idkac/emg2qwerty))。把带宽与帧率拆开，是往届留下的最明确的空白之一。

## sEMG 与 ASR 文献为每个消融方向写好了可证伪的预测

课程的可选方向在 sEMG 与 ASR 文献中都有现成证据，但几乎全部来自离散手势分类或大规模语音识别。这些证据的价值，在于给出本项目可以证实或证伪的预测，而不是直接给出答案。如果报告里能写出"文献预测 X，我们观察到 Y，原因是 Z"，那正是 Insight 评分要的东西。

### 采样率：分类任务降到 500 Hz 只损失 1–2 个点，序列解码尚无数据

先看频谱本身。表面肌电的频谱主要分布在 20–500 Hz，主能量集中在 50–150 Hz，但更高频段仍含重要能量 ([Phinyomark et al. 2018](https://doi.org/10.3390/s18051615))。200 Hz 的 Myo 手环记录不到可达 300–500 Hz 的完整频谱，但保留了手势分类所需的大部分信息 ([Pizzolato et al. 2017](https://doi.org/10.1371/journal.pone.0186132))。Meta 的手环模拟带通到 850 Hz，MPF 的 6 个频带有一半在 250 Hz 以上 ([Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/))。

再看离散分类研究的结果。**从 1 kHz 降到 500 Hz，准确率只下降 0.8 个点（健全受试者）或 2.2 个点（截肢者）**；降到 400 Hz，下降 1.3–2.8 个点 ([Li et al. 2010](https://doi.org/10.1109/IEMBS.2010.5626224))。降到 200 Hz 时，视特征不同下降 2–56 个点：自回归与倒谱等"频谱形状"特征损失超过 35 个点，幅值类特征最稳健 ([Phinyomark et al. 2018](https://doi.org/10.3390/s18051615))。在已检索的文献中，没有任何研究在连续或序列 sEMG 解码上测量过采样率；emg2pose、Nature 2025、MyoCodec 与 Typing Matters 都没有做。所以这项消融本身就是新证据。

实验的前提是只让带宽变化。具体做法是用抗混叠、零相位的分级降采样，例如 `scipy.signal.decimate` 或 `resample_poly` ([SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.decimate.html))，并让 n_fft 与 hop 随采样率等比缩放，使帧率恒为 125 Hz、频率分辨率恒为 31.25 Hz：

| 采样率 | n_fft / hop | 每通道频率 bin 数 |
|---|---|---|
| 2 kHz | 64 / 16 | 33 |
| 1 kHz | 32 / 8 | 17 |
| 500 Hz | 16 / 4 | 9 |
| 250 Hz | 8 / 2 | 5 |

还需要两个对照。为了区分"输入维度变小"与"信息变少"，可以加一个只做低通、保持 2 kHz 采样和 n_fft 64 的带宽对照。另外，在全带宽模型上测试时把高频 bin 置零：置零回答的是"模型是否在用高频"，重训回答的是"高频是否有信息"，两者互为补充。

结合 SplashNet"6 个粗频带不损失精度"的发现，可以提出一个可证伪的预测：2 kHz 到 1 kHz 几乎持平，500 Hz 小幅上升，250 Hz 明显上升。原因是 Nyquist 频率 125 Hz 已切入 50–150 Hz 的主能量带，经过 40 Hz 高通后只剩 40–125 Hz（推断）。如果 1 kHz 就已明显变差，则说明键击解码依赖 500 Hz 以上的运动单位动作电位细节——这本身就是一个比分类文献更强的结论。

### 通道：精选子集接近全阵列，均匀抽取和测试时缺失的代价更大

分类文献的证据很一致。在假肢分类中，精心挑选的 12 个电极只比全高密度阵列低 1.2 个点 ([Huang et al. 2008](https://doi.org/10.1109/TNSRE.2007.910282))。健全受试者在 8 个电极均匀分布时，准确率显著下降；放在最优位置时则不下降 ([Daley et al. 2012](https://doi.org/10.1016/j.jelekin.2011.12.012))。多类别、细粒度任务对通道减半更敏感：41 类动作上，8 通道对 16 通道为 55.31% 对 69.04% ([Pizzolato et al. 2017](https://doi.org/10.1371/journal.pone.0186132))；16 通道手环上，从 8 通道增到 16 通道提升 3.2–5.3 个点 ([Zhang et al. 2023](https://doi.org/10.3390/s23104940))。

往届学生在 emg2qwerty 上的曲线与此一致 ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty))：

| 团队 / 模型 | 每只手环的电极数 | test CER |
|---|---|---|
| mingwen1022 / BiLSTM | 16、12、8、4 | 20.08%、22.63%、26.35%、37.97% |
| mingwen1022 / Transformer | 4 | 74.53%（崩溃） |
| samcby / BiLSTM | 8、12、16 | 24.44%、17.38%、13.12% |

这些曲线都只用了"取前 N 个"或"均匀抽取"，文献指出的三个要点都没有被检验。

其一，"测试时屏蔽通道"与"每档重新训练"回答的是不同问题。没有经过通道 dropout 训练的模型，测试时丢掉 10% 的通道，准确率会从 0.876 跌到 0.498；用混合比例的 dropout 训练后，则为 0.856 ([Tyacke et al. 2023](https://arxiv.org/abs/2309.11086))。

其二，抽稀之后，band rotation 的含义变了。Meta 手环的周向电极间距为 10.6–15 mm，接近前臂肌电约 5–10 mm 的空间带宽 ([Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/))。隔一取一后，间距变为约 21–30 mm，阵列在空间上欠采样，±1 的 band rotation 此时相当于物理上 ±2 个槽位的偏移（推断）。而且，无偏移时更密的阵列表现更好，但在垂直于肌纤维方向发生偏移时，更密反而更差 ([He et al. 2019](https://doi.org/10.1109/JBHI.2018.2805760))。所以 16 个电极不一定是跨 session 最稳健的配置。

其三，可学习的通道选择在 sEMG 上还没有先例。带温度退火与去重惩罚的 concrete/Gumbel-softmax 选择层，在 EEG 上不逊于贪心前向选择 ([Strypsteen & Bertrand 2021](https://arxiv.org/abs/2102.09050))。但我们没有找到任何经同行评审的 sEMG 应用，往届也只有一个没有公开结果的 L1 门控仓库。

另外两点也值得在报告中讨论。每次重新佩戴手环时旋转角度不定，电极编号并不对应固定的解剖位置，因此学到的选择是否跨 session 稳定，本身就是一个结果。单手消融目前没有直接证据；可以预期错误会不对称地集中在另一只手负责的按键上，最好按键盘分区统计每只手的字符错误率。

### 数据量与跨 session：新增 session 主要增加放置多样性

单 session 训练的 sEMG 分类器，跨天或重新佩戴后通常损失 10–30 个点。同日内误差为 9.12%，跨日为 21.88% ([Waris et al. 2019](https://doi.org/10.1109/JBHI.2018.2864335))；NinaPro DB6 跨采集平均低 27% ([Palermo et al. 2017](https://doi.org/10.1109/ICORR.2017.8009405))。高密度数据上，session 内准确率 90.4%，跨 session 只有 58.9%；而用 AdaBN 在新 session 的无标签数据上重估 BatchNorm 统计，可以把 62.7% 提到 82.3% ([Du et al. 2017](https://doi.org/10.3390/s17030458))。

还有三条相关规律。垂直于肌纤维方向的电极偏移危害最大，对手环来说就是周向旋转 ([Young et al. 2011](https://doi.org/10.1109/TBME.2011.2159216))；±1 的 band rotation 正好模拟了约 10.6–15 mm 的周向偏移（推断）。跨日误差在约 4 天后进入平台期 ([He et al. 2015](https://doi.org/10.1088/1741-2560/12/4/046005))。迁移学习的收益在数据最少时最大：Myo 数据上，1 个循环时提升 3.4 至 5.7 个点，4 个循环时只剩 0.3 至 0.7 个点 ([Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269))。

本被试的 session 日历，让"放置多样性还是录制时长"可以被直接检验。按 session 名中的日期，16 个训练 session 中有 10 个录于 2021 年 6 月 2–5 日，6 个录于 7 月 21–22 日。**val（6 月 4 日）与 test（6 月 2 日）都在 6 月，而且各自与 2 个训练 session 同日录制** ([course single_user.yaml](https://github.com/Calvin-Pang/emg2qwerty/blob/main/config/user/single_user.yaml))。同日的 session 之间同样摘戴过手环 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))，所以同日也意味着不同放置，只是皮肤与打字状态更接近。

据此可以设计对照：在相同 session 数下，比较"只用 6 月""只用 7 月"与"混合"三种训练集；再加一个时长匹配的对照，例如 8 个半长 session 对 4 个完整 session。这样就能把一条单调的数据曲线，升级为"多录几天还是多录几小时"的结论。

往届的数据曲线还藏着一个问题。BiLSTM 在 4 个和 2 个 session 时 CER 约 100%，而 Transformer 在同样数据下为 41.60% 与 70.44% ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a))。这与"Transformer 更吃数据"的常识相反。更可能的解释是：在固定 epoch 的预算下，小数据档的梯度步数太少，模型困在 CTC 的全 blank 平台上（推断）。要区分"优化失败"与"信息不足"，需要用固定的梯度步数而不是 epoch 数设定预算，每档抽取多个随机子集，并像 Nature 2025 那样拟合 Er = e + A/N^α 形式的幂律 ([Kaifosh et al. 2025](https://www.nature.com/articles/s41586-025-09255-w))。

### 增广：收益随训练–测试偏移和数据量变化

离散分类中，高斯噪声、模拟疲劳与模拟电极位移都没有显著帮助，只有滑窗显著有效 ([Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269))。幅值扭曲在强基线上只带来 1–1.7 个点，合成 sEMG 反而有害 ([Tsinganos et al. 2020](https://doi.org/10.3390/s20174892))。在 128 个通用时间序列数据集上，增广在小训练集上收益更大，而 LSTM 类模型对增广的反应较差 ([Iwana & Uchida 2021](https://doi.org/10.1371/journal.pone.0254841))。

ASR 文献则显示，注意力模型更依赖强正则。据摘要，SpecAugment 的一个变体让 Transformer 相对提升 33%，LSTM 只提升 15% ([Zeyer et al. 2019](https://arxiv.org/abs/1905.03072))。dropout 对 Transformer 必不可少，对 RNN 却无益 ([Karita et al. 2019](https://arxiv.org/abs/1909.06317))。Kao 实验室在神经语音解码中，更是平均掩掉一半以上的输入来训练小 Transformer ([Feghhi et al. 2025](https://arxiv.org/abs/2507.02800))。

把这些证据与前两节放在一起，可以得到一个统一的解释：模拟跨用户、跨放置变化的增广，在训练–测试偏移大时（zero-shot）有益；在偏移小、数据充足时（同一用户、16 个放置），主要引入偏差；而注意力模型比 RNN 更需要强掩码。往届单被试 RNN 关掉 SpecAugment 后普遍变好，正与此吻合：13.59% 降到 11.89%，18.54% 降到 16.30%，关闭时 16.47% 对强掩码时 18.33% ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [JustinFCalderon](https://github.com/JustinFCalderon/semg-keystroke-decoding); [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt))。

还有一个 CTC 特有的机制值得检验（推断）。数据集的平均打字速度为每秒 4.4 键 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))，所以一个 200 ms 的时间掩码约抹掉 0.9 次按键的证据，3 个掩码约覆盖 4 s 窗口的 15%。但对应的标签仍留在目标序列中。对数据稀缺的单被试模型来说，这更像标签噪声，而不是正则。

所以最有洞见的设计，是一个"增广 × 数据量 × 架构"的小型析因实验。例如，在 4 个与 16 个 session、BiGRU 与 Conformer 上分别开关 SpecAugment，并让掩码长度与按键间隔对齐。

### CTC 机制：帧率上限、270 倍长度失配与发射延迟

**帧率上限。** CTC 要求输出帧数不少于标签数加上相邻重复字符数。以 125 Hz 帧率、平均每秒 4.4 键计，每个按键约有 28 帧；最快的被试（每分钟 439 键）也有约 17 帧 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))。DeepSpeech2 的英文字符模型从 stride 3 增到 stride 4 时，WER 从 15.01% 升到 18.86%；按其英文每秒约 14.1 个字符折算，退化发生在约 1.8 帧/字符处 ([Amodei et al. 2016](https://arxiv.org/abs/1512.02595))。据此推断，相对 125 Hz 的时间降采样，以 4× 为实际上限。

PyTorch 的 `zero_infinity` 会把"输入太短、无法对齐"的样本损失静默置零 ([PyTorch CTCLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html))，所以每个配置都应先统计不可行窗口的比例，而不是依赖它兜底。至于 2× 降采样为什么对 RNN 有帮助，有三个候选机制：序列缩短让梯度传播更容易，blank 帧的比例下降，以及相邻帧被平滑。可以通过比较 TDS（核宽随降采样缩放）与 BiGRU 的敏感度，并记录每帧的 blank 概率，来区分这三个机制。

**长度失配。** 这是往届最致命、也最少被解释的问题。官方协议把整段 session 一次性送进模型 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))。一段 18 分钟的 session 在 125 Hz 下约有 1.35×10^5 帧，约为 4 s 训练窗（500 帧）的 270 倍。语音领域的教训很直接：训练语句不超过 17 s 的注意力模型，在长音频上 WER 高达 67.1%，其中 63.2 个点是删除错误；重叠分段推理把它拉回到 11.6%–12.8% ([Chiu et al. 2019](https://arxiv.org/abs/1911.02242))。在短查询上训练的单向 LSTM RNN-T，在有声书上 WER 为 49.0%（删除占 43.6 个点）；训练时以 0.5 的概率在相邻片段之间传递隐藏状态后，降到 16.2% ([Narayanan et al. 2019](https://arxiv.org/abs/1910.11455))。绝对位置编码也无法外推到更长的序列 ([Likhomanenko et al. 2021](https://arxiv.org/abs/2106.03143))。

CTC 的逐帧输出让修复变得简单：重叠分块推理，丢弃每块边缘的 logits，在时间上拼接，然后对整段只跑一次 greedy 或 LM beam search，结果与整段推理几乎相同 ([Hugging Face](https://huggingface.co/blog/asr-chunking))。这也为往届 GRU 的 val/test 背离提供了一个可检验的诊断：如果是长序列失效，test 的删除错误率（DER）应在 CER 中占主导，而且分块推理应能恢复成绩（推断）。

**延迟。** 延迟研究有现成的方法和标签。流式 CTC 用 320 ms 的块时，WER 从 3.24%/7.89% 升到 4.56%/12.21%，平均起始延迟 273 ms；加入延迟惩罚可以把延迟压到 −18 ms，代价是 WER 升到 6.44%/15.53% ([Yao et al. 2023](https://arxiv.org/abs/2305.11539))。sEMG 通常比动作早几十毫秒出现 ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))，MyoCodec 发现前瞻为 −20 ms 时解码最好 ([Lee et al. 2026, MyoCodec](https://arxiv.org/html/2609.36687))。Typing Reinvented 报告，因果 TDS 只比非因果版本略差，因果 Conformer（10.10%）甚至略好于非因果 TDS（10.86%）([Lee et al. 2025](https://arxiv.org/html/2511.18213))。数据加载器为每个字符保存了按键时刻 ([data.py](https://github.com/facebookresearch/emg2qwerty/blob/main/emg2qwerty/data.py))，因此无需强制对齐，就能直接测量"CTC 峰值帧减按键时间"的发射延迟，并检验负延迟是否可行。

**训练与解码技巧。** 这一层面还有两条低成本的经验。第一，在中间层加一个权重为 0.3 的辅助 CTC（InterCTC），在 81–207 小时的语料上带来 7%–18% 的相对增益，推理时零成本 ([Lee & Watanabe 2021](https://arxiv.org/abs/2102.03216))。第二，LM 权重与插入奖励应在与 test 同样方式解码的 val 上调，模型也应按 LM 解码后的 CER 来选。Brain-to-Text '24 的经验是：音素错误率更低的模型，经过 n-gram LM 后 WER 反而可能更高；而把多个解码器的输出用微调 LLM 合并，能把 WER 从 8.09% 降到 5.77% ([Willett et al. 2024](https://arxiv.org/abs/2412.17227))。

## 七个空白、一套纪律、一个禁区：把项目做到 outstanding

### 七个尚无人回答的问题

把四类来源放在一起看，至少有七个问题还没有人回答过。

第一是序列 sEMG 解码的带宽效应。Meta、学术后续工作与经典 sEMG 文献，都没有在帧率固定的前提下测过采样率；往届学生的曲线又混入了帧率。

第二是单被试、从零训练设定下的受控架构对比。学术界的架构比较全部基于约 100 名用户；往届学生的对比又混入了前端、预算、增广与测试协议，也没有人检验双向 RNN 的优势在 LM 解码后是否会缩小。

第三是可学习的电极选择，包括它跨 session 是否稳定，以及单手解码的不对称代价。

第四是单被试的 session 级学习曲线，以及"放置多样性"与"录制时长"的分离。

第五是逐 session 归一化与测试时适应。除 SplashNet 的 RTN 外，emg2qwerty 上没有 AdaBN、域对抗或用户嵌入的报告。

第六是 CTC 发射时刻相对按键的延迟、负延迟的可行性，以及按键盘几何（同指、邻键、同手）分解的错误结构。即使在官方协议上，也没见过按键级或手指级的错误分解。

第七是统计可靠性。Meta 的 ± 是用户间差异，往届学生没有报告过任何 seed 方差。

此外，Meta 只做了定性陈述的几项设计（SpecAugment、1 s 感受野、频谱与整流的比较），在单被试上也从未被量化。

### 按性价比排序的实验组合

距 12 月 7 日截止只剩约四天。合理的策略是"两项必做 + 两项机制型消融 + 一项招牌"，而不是把五个方向都做浅。下表按证据强度、新颖度与成本排序，训练成本为粗略估计：

| 优先级 | 实验设计 | 回答的问题 | 主要依据 | 训练成本（估计） |
|---|---|---|---|---|
| 必做 | 受控架构对比：共享频谱 + rotation-invariant MLP 前端，参数 1–10M，相同梯度步数，至少 3 个 seed；包括 TDS、BiGRU 或 BiLSTM、TDS → BiGRU、单向 GRU，以及小 Conformer（RoPE 或相对位置编码，加分块推理）；TDS 要获得与 RNN 同等的调参，包括关闭 SpecAugment、核宽随帧率缩放 | 双向性、上下文长度与前端各值多少 CER | [Mehlman et al. 2025](https://arxiv.org/html/2507.22094v1); [Miyazaki et al. 2024](https://arxiv.org/abs/2406.16808) | 中等，约 10–15 runs |
| 必做 | 每个模型同时报告 greedy 与 backspace-aware 6-gram beam；在整段 val 上网格搜索 LM 权重与插入奖励；给出 S/D/I、键盘几何与含退格片段的分项 CER | LM 修掉了哪类错误；双向 RNN 对 TDS 的优势在 LM 下是否缩小 | [Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3); [Hadidi et al. 2025](https://arxiv.org/html/2506.12356v2) | 无需训练 |
| 强烈推荐 | 帧率与带宽解耦：固定带宽，扫 hop（250、125、62.5、31.25 Hz）；固定 125 Hz 帧率与 31.25 Hz 分辨率，扫采样率（2k、1k、500、250 Hz）；加低通带宽对照与测试时频带置零 | 降采样为什么帮 RNN；键击解码需要多宽的频带 | [Amodei et al. 2016](https://arxiv.org/abs/1512.02595); [Phinyomark et al. 2018](https://doi.org/10.3390/s18051615) | 约 8–12 runs |
| 强烈推荐 | 数据效率：固定梯度步数，每档多个随机子集，拟合幂律；加 6 月、7 月、混合与时长匹配对照 | 多录几天还是多录几小时；小数据下的崩溃是否为优化失败 | [Waris et al. 2019](https://doi.org/10.1109/JBHI.2018.2864335); [Kaifosh et al. 2025](https://www.nature.com/articles/s41586-025-09255-w) | 约 8–12 runs |
| 招牌（三选一） | 可学习电极门控（concrete/Gumbel 或 L1），对比均匀抽取与通道 dropout 训练；单手消融，按手统计字符错误 | 哪些电极重要；选择是否跨 seed 稳定 | [Daley et al. 2012](https://doi.org/10.1016/j.jelekin.2011.12.012); [Strypsteen & Bertrand 2021](https://arxiv.org/abs/2102.09050) | 约 5–8 runs |
| 招牌（三选一） | 打字感知 LM：用训练 session 估计的错字与退格统计，向 WikiText-103 注入错误，重建含退格 token 的 6-gram KenLM，并关闭解码器的退格退分逻辑 | 建模"打字"比建模"英语"好多少 | [Durgam et al. 2026](https://arxiv.org/html/2611.18464); [decoder.py](https://github.com/facebookresearch/emg2qwerty/blob/main/emg2qwerty/decoder.py) | 无需训练，但要改解码配置 |
| 招牌（三选一） | 延迟–精度曲线：前瞻从 0 扫到 500 ms，用逐字符按键时间戳测量 CTC 峰值相对按键的发射延迟，检验负延迟 | 实时打字需要多少前瞻 | [Yao et al. 2023](https://arxiv.org/abs/2305.11539); [Lee et al. 2026, MyoCodec](https://arxiv.org/html/2609.36687) | 约 4–6 runs |
| 低成本补充 | 用 RTN 式逐 session 因果归一化替换首层 BatchNorm | 新一次佩戴带来的统计偏移有多大 | [Hadidi et al. 2025](https://arxiv.org/html/2506.12356v2) | 2–3 runs |
| 条件性 | 用排除 89335547 的其他用户预训练再微调；或者用只见过另一名用户的 personalized-randominit 检查点初始化 | 跨用户先验值多少 | [Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3); [Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269) | 前者高，后者低 |

前两行排在最前，是因为它们必做而且便宜。双解码还能把强制的架构对比，变成一个关于"隐式 LM"的洞见：如果双向 RNN 对 TDS 的优势在 6-gram 下缩小（SplashNet 在双手联合编码器上就看到过这种现象），那么 RNN 的一部分"胜利"来自学到的语言先验，而不是更好的肌电建模。

把参数预算控制在 1–10M 也有依据。16 个 session 估计约 5 小时、约 2.2×10^6 帧，比 LibriSpeech-100 小一个数量级以上；而在 LibriSpeech-100 那个规模上，纯 Transformer 已明显落后于 Conformer、E-Branchformer 与双向 Mamba ([Miyazaki et al. 2024](https://arxiv.org/abs/2406.16808))。帧率与带宽解耦，则把往届最常见的方向变成了最严谨的一项。

三个招牌各有侧重。可学习电极门控风险最低，结果可以直接画成电极重要性图。打字感知 LM 几乎不耗 GPU，但仓库解码器目前让"打错再删"在 LM 上不付代价；要让 LM 学会退格，必须把退格放进 LM 词表，并关闭这段退分逻辑。延迟研究直接用上已核实的逐字符时间戳，故事最贴近实时打字接口。

性能方面的参照：在往届数据中，greedy test CER 低于约 13% 已属第一梯队；greedy 低于约 11%，或 LM 解码低于约 7%，就追平或超过了公开的最好结果。最可能的配方是：约 62.5 Hz 帧率的 BiGRU 或 CNN+BiGRU，弱化或关闭 SpecAugment，训练步数相当于 150 epoch，在整段 val 上调好 LM beam，再加同架构的多 seed 集成。

### 让结论经得起复核的方法纪律

所有对比都应在相同梯度步数、相同前端下进行，并报告用 `numel` 实测的参数量（Meta 从未报告过参数量）。关键对比至少跑 3 个 seed，报告 seed 间的均值 ± 标准差，并在文中说明它与 Meta 的"用户间 ±"含义不同。由于 test 只有一个 session，应在 session 内按提示文本片段做配对 bootstrap，给出两个模型 CER 差值的置信区间。

说明文件要求用 val 做模型与超参选择，test 只做最终评测 ([Fall 2026 Handout #18](<../final_project (1).pdf>))。Nature 2025 在报告带 early stopping 的个性化结果时，也特意注明那只是验证集结果 ([Kaifosh et al. 2025](https://www.nature.com/articles/s41586-025-09255-w))。val 也应以整段方式解码，用于模型选择与 LM 调参；分窗得到的数字要单独标注。每个配置训练前，先统计 CTC 不可行窗口的比例。

提示文本有一部分取自英文 Wikipedia ([Sivakumar et al. 2024](https://arxiv.org/html/2410.20081v3))，而 6-gram LM 的训练语料 WikiText-103 同样来自 Wikipedia。建议仿照 EMNLP 2026 的记忆化检查 ([Wang, Shu & Koike 2026](https://aclanthology.org/2026.emnlp-main.598.pdf))，报告 test 提示文本与 LM 语料之间、以及与训练提示文本之间的字符 n-gram 重叠，以量化 LM 收益中可能来自"背过原句"的部分。

说明文件还要求提交代码以供验证，保留口试核查的权利，并要求写 AI Usage Statement。因此，每个数字都应能追溯到具体的日志与配置。正文的引言应围绕研究问题展开，并在末尾用要点概括发现，而不是罗列实现了哪些方法 ([Fall 2026 Handout #18](<../final_project (1).pdf>))。

### 禁区：generic.ckpt 与其他隐性的测试集训练

`generic.ckpt` 的泄漏已经可以逐行确认。在本地的 `generic.yaml` 中，train 块为第 4–1678 行，val 块为第 1679–2063 行。**课程的 test session（2021-06-02-1622682789）在第 916 行，val session（2021-06-04-1622862148）在第 1120 行，两者都在 train 块里。** 而 generic val 块里本被试的两个 session（1622764398 与 1622766673），恰好是课程的训练 session ([generic.yaml](https://github.com/facebookresearch/emg2qwerty/blob/main/config/user/generic.yaml); [course single_user.yaml](https://github.com/Calvin-Pang/emg2qwerty/blob/main/config/user/single_user.yaml))。也就是说，这个检查点既在课程的 test 与 val 上训练过，又用本被试的数据挑选过检查点。官方 README 也只把它用于留出的 user0–user7 ([emg2qwerty README](https://github.com/facebookresearch/emg2qwerty))。另外，本地 `models/` 下的检查点目前只是 Git LFS 指针（真实文件约 63.6 MB），尚未下载。

同样的问题还会以其他形式出现。从 `generic.ckpt` 初始化的 personalized-finetuned 检查点会继承这一污染（推断）。任何在官方 generic 划分上训练的公开模型（如 SplashNet 发布的检查点）都包含本被试的数据。预训练语料包含 emg2qwerty 的基础模型或编解码器也有风险：BioCodec 用 emg2qwerty 预训练，PhysioWave-T 用了 2,359,161 个 emg2qwerty 一秒窗 ([BioCodec](https://arxiv.org/html/2510.09095); [PhysioWave-T](https://arxiv.org/html/2611.08969))。它们可能在自监督阶段见过 test session 的原始信号。虽然没有标签、程度较轻，这仍属转导式暴露，必须披露，最好避免。

干净的替代有两条。一是从 `generic.yaml` 中删去 89335547 后重新预训练，说明文件允许使用其他被试；NEMAR 的 BIDS 重发版（223 GB）支持逐文件下载，可以只取一部分用户，但需要写新的加载器 ([NEMAR nm000104](https://nemar.org/dataset/nm000104))。二是使用 8 个 personalized-randominit 检查点：它们只在各自的留出用户上训练，按协议推断对本被试是干净的。不过 Nature 2025 显示，用他人数据做个性化通常有害 ([Kaifosh et al. 2025](https://www.nature.com/articles/s41586-025-09255-w))，所以这条路的收益仍是开放问题。

唯一公平的外部参照，是 Meta 的 personalized random-init（15.38% 与 9.55%，8 人平均）。任何微调或多用户预训练得到的数字（3.4%–7%），都不应拿来对标。

其余陷阱还包括以下几项。在整段 session 上使用绝对位置编码的 Transformer。把时间降采样推到 CTC 不可行的区域。默认沿用为多用户设计的强增广。让 baseline 得到比新模型少的调参预算。用 LLM 把输出"改通顺"——参考序列本身就含错字和退格。用整段 test 的统计量做非因果归一化而不披露；只用过去数据的因果 RTN 不在此列。

## 结论

这次调研最重要的认识是：单被试从零训练，与 Meta 及学术界的多用户基准，是两个不同的问题。为跨用户泛化设计的手段，如激进通道掩码、强 SpecAugment、可学习的原始波形前端，在多用户 zero-shot 上价值巨大，在单被试上却打平甚至有害。反过来，单被试上最有效的杠杆，即让帧率与 CTC 标签密度相匹配、减弱增广、给解码器加上打字先验，在多用户文献里只是配角。因此，报告的核心论点不必是"哪个架构最好"，而可以是：**单被试键击解码的瓶颈在于时间分辨率、信号带宽与解码先验三者的匹配，而不同架构对这三者的敏感度不同。** 这个命题可以用上文列出的受控实验直接检验，往届项目与已发表文献都还没有回答过。

第二个认识关乎"outstanding"的含义。往届的最好数字（6.81%）已经说明，性能分可以靠 LM 解码和几个现成配方拿到。真正稀缺的是可复核的机制性证据：带宽与帧率分离后的曲线，固定梯度步数下的学习曲线，带 seed 方差和配对 bootstrap 的对比，整段与分窗并列的测试协议，以及一段逐行核实过的泄漏审计。往届没有一个团队写过最后两项，而它们的成本几乎为零。在 Insight 与 Write-up 两项上，严谨本身就是一种创新。
