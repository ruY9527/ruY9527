# AgentFusion 深度剖析（三）：粒度不对称与 Grounding 范式

> **本文档定位**：前两份文档（`AgentFusion_改造方案.md`、`AgentFusion_深化_动机创新与模块设计.md`）已经把"换血 + 加 Agent"的框架搭起来了。但有一个更根本的裂缝，是在反复追问「原文到底是整图融合还是分割融合」时暴露出来的——**语义与空间在结构上的分离**。本文档把这个裂缝挖到底，并据此把我们的改造从「换模块」升级为「补范式」。

---

## 〇、一句话总纲

> CO2IF 最根本的问题不是"没用语义分割"，而是**文本语义与空间位置在结构上互相分离**：文本是「空间盲」的概念序列（知道"棕色"、不知道棕在哪），图像是「语义盲」的空间网格（知道第 37 号 patch 在哪、不知道它是马还是玩偶）。CO2IF 用最优传输在两者之间做**无根桥接**，所以必然出现它自己承认的 "fuzzy rough matching"。

> 我们的改造因此不该停留在"换个对齐算法"，而应该**补上语义落地（Grounding）这一缺失的范式环**：让 Agent 把「概念」显式锚定到「区域」，先 grounding、再融合。这就是本文的核心增量。

---

## 一、粒度不对称：CO2IF 最根本的裂缝

### 1.1 三层粒度的精确还原（带原文证据）

先厘清一个容易混淆的点：CO2IF 的"粒度"不是单一值，而是三个层面各不同。

| 层面 | 粒度 | 原文证据 | 携带什么 | 不携带什么 |
|------|------|----------|----------|-----------|
| **语义来源** | 整图一句 | Fig.1："A brown horse and a striped man stuffed toy are displayed with a math whiteboard and color chart." | 全图所有物体的概念 | 逐物体/逐区域的标注 |
| **CLIP 对齐** | 图-句对 | Eq.(16) Lsim，batch 内 yᵢ·tᵢ 对比 | 图级 ↔ 句级对应 | 空间内部对应 |
| **COT 对齐** | 空间 patch ↔ 词 token | "feature sequences X ∈ R^{Nv×B} and T ∈ R^{Nl×B}... fine-grained correspondences" | patch ↔ token 的软匹配 | 显式区域/物体边界 |

关键：**COT 这一步是细粒度的**（patch 级），但它的细粒度是"无结构的细粒度"——不是"有语义的区域级"，而是"无语义的网格级"。

### 1.2 文本侧解剖：空间盲的概念序列

文本经过 CLIP text encoder 后，变成 `T ∈ R^{Nl×B}`，即 Nl 个词/子词 token。我们要看透它的**信息结构**：

**它携带的信息**：
- 概念：`horse`、`toy`、`whiteboard`
- 属性：`brown`、`striped`、`math`
- 关系：`displayed with`（共存关系）、`are displayed`（空间并列）

**它不携带的信息**：
- **空间位置**。"brown" 这个 token 的 embedding，是"棕色"这个概念在语义空间的一个点，它**完全不知道**"棕色"出现在图像的哪个坐标。"horse" 的 embedding 不知道马在图的左上还是右下。

一句话：**文本是「空间盲」的**——它有丰富的概念轴，但概念轴和空间轴是正交的，文本里没有空间轴的信息。

### 1.3 图像侧解剖：语义盲的空间网格

HSI 特征 `X ∈ R^{Nv×B}`，Nv 是空间 patch 数（ViT/Mamba 式地把图切成规则网格，每块一个 B 维特征向量）。

**它携带的信息**：
- 空间位置：第 37 号 patch 的坐标是确定的
- 光谱特征：这个 patch 的 B 维光谱响应

**它不携带的信息**：
- **语义标签**。模型**不知道**第 37 号 patch 属于"马"还是"玩偶"还是"背景"。patch 只是网格切出来的原始块，没有经过任何物体检测/分割/识别。

一句话：**图像是「语义盲」的**——它有确定的空间轴，但空间轴上没有"这是什么"的语义标注。

### 1.4 无根桥接的数学本质

CO2IF 的 COT 试图把这两个"盲"的东西桥起来：

```
P*_lv = argmin_{P_lv}  Σᵢ Σⱼ C_lv(i,j)·P_lv(i,j) + β(∇P_lv(i,j))²     (Eq.1)
C_lv(i,j) = (1 − Xᵢ·Tⱼ / ‖Xᵢ‖‖Tⱼ‖) · G(X,T)                            (Eq.3)
```

其中 `P_lv ∈ R^{Nv×Nl}`，i 遍历空间 patch，j 遍历文本 token。

这个数学的**结构缺陷**在于：

1. **桥的两端都缺锚**。patch 端缺语义锚（不知道自己是马），token 端缺空间锚（不知道马在哪）。OT 只能在两个"盲"向量之间算相似度，没有 ground truth 可以校正。

2. **匹配是自由的、无约束的**。Eq.(1) 里没有任何一项说"这个 patch 必须匹配这个 token"。所有 patch 对所有 token 自由匹配，唯一的约束是互信息 `G(X,T)` 这个**软**约束（Eq.3）。

3. **空间邻近性被完全忽略**。文本是 1D 序列，图像是 2D 网格。OT 匹配时**不建模任何空间邻近性**——"horse" 这个词 token 理论上可以匹配到图上任意角落的 patch，哪怕那个 patch 和马的区域毫不相干。

### 1.5 为什么"能对上"，但"对不牢"

**能对上**，是因为 CLIP 共享空间的存在。原文说 "Nv and Nl both derived from the output of CLIP"，即 HSI patch 特征（经 adapter 投影）和文本 token 都被塞进了同一个语义空间。在这个空间里，"horse" 的词向量天然和"马所在 patch"的视觉向量接近，所以相似度能给出一个大致正确的匹配。

**对不牢**，是因为三个结构性漏洞：

| 漏洞 | 后果 |
|------|------|
| **一词多 patch** | "brown" 一个词要同时匹配马的身体、色卡上的棕色块、玩偶的棕色部分——一个概念被摊到多个空间位置，且这些位置之间没有约束 |
| **无空间邻近约束** | 匹配结果在空间上可以"断裂"，同一物体的相邻 patch 可能被匹配到不同 token |
| **无 ground truth 校正** | 训练时没有"这个 patch 属于哪个短语"的标注，OT 学到的匹配是无监督的软结果 |

### 1.6 "fuzzy rough matching" 的必然性

原文在 Eq.(2) 互信息那一节，其实已经**自己招了**：

> "Considering the possibility of **fuzzy rough matching** in the optimal transmission process..."

这不是作者的谦虚，而是**这个结构的必然结果**。在没有 grounding 的前提下，让空间盲的文本去匹配语义盲的 patch，只能得到"模糊粗糙"的匹配。互信息 `G(X,T)` 只是给这个模糊匹配打了个补丁，但补丁治不了根——**根的问题是"桥两端都没有锚"**。

> 结论：CO2IF 的 fuzzy 不是"算法不够精细"，而是"结构上就缺了 grounding 这一环"。这是它最深、也最容易被忽略的裂缝。

---

## 二、Grounding：缺失的那一环

### 2.1 形式化：融合 = Grounding ∘ Fuse

我们把 HS/MS 融合的语义引导部分，形式化成一个两步过程：

```
传统（含 CO2IF）：  语义 ──(soft match)──► 融合网络          # 无 grounding
我们：              语义 ──(grounding)──► (区域, 属性) ──► 融合网络   # 有 grounding
```

**Grounding（语义落地）** 的定义：把语言表达锚定到图像空间，建立「哪个短语 ↔ 哪个区域 ↔ 什么属性」的显式对应。

这是一个在视觉-语言领域非常成熟的独立任务（phrase grounding / visual grounding / referring expression comprehension），CO2IF 完全跳过了它，直接用 soft matching 代替。

### 2.2 Grounding 三要素

一个完整的 grounding 结果包含三件事：

```
referring expression  "brown horse"
        │
        ├── referent（指称对象）: horse
        ├── region（空间区域）   : 马的 bounding box / mask（这一块空间）
        └── attribute（属性）    : brown（这个概念作用在这个区域上）
```

对照 CO2IF：它只有「概念」和「patch」，**缺了"region"这个中间锚**。概念直接撞到 patch 上，没有"概念属于哪个区域"这个桥梁。

### 2.3 CO2IF 缺的就是"region"这个锚

再精确一次：

| | CO2IF 有 | CO2IF 缺 |
|---|---------|---------|
| referent（概念） | ✅ 有（文本 token） | — |
| attribute（属性） | ✅ 有（文本 token，混在概念里） | 未显式分离 |
| region（空间区域） | ❌ **只有无结构的 patch** | 缺显式的、有语义的区域 |

所以我们的核心命题可以极其清晰地陈述：

> **CO2IF 有「概念」，有「空间 patch」，但缺「概念到空间的显式锚定（region）」这个中间层。补上这个锚，就是 grounding。**

### 2.4 Grounding 为什么"补得动"（领域成熟度）

grounding 不是我们要发明的新东西，是已有成熟工具：
- CLIP 本身就有零样本 phrase grounding 能力（用 phrase 去扫图像，找最大响应的 patch）；
- 检测/分割模型（SAM、Grounding DINO、detr 系列）能给出显式 region；
- 视觉-语言模型（VLM）能直接回答"马在哪"。

所以我们的 grounding 模块**技术上可行、且有现成预训练件可用**（冻结用，不用从零训）。这降低了我们的实现门槛，也增强了说服力。

---

## 三、Agent 为什么是 Grounding 的天然载体

### 3.1 Grounding 是"决策"，不是"映射"

soft matching（OT）是一个**映射**：给定特征，算出匹配矩阵。它是前馈的、确定的、无自我校正的。

grounding 是一个**决策**：看场景 → 判断哪些物体重要 → 找出它们的区域 → 决定强调哪些属性。它涉及：
- 感知（图里有什么）
- 理解（物体是什么、属性是什么）
- 定位（物体在哪）
- 取舍（哪些物体对重建难、值得强调）

这四条正是 Agent 的核心能力。**grounding 天然是 Agent 该干的活。**

### 3.2 Agent 的可迭代 grounding

更重要的是，Agent 的 grounding 是**可迭代、可验证、可修正**的：

```
第 1 轮：Agent 粗 grounding（大致定位马、玩偶）
    ↓
融合 → PC-Critic 发现"马腿边缘重建差"
    ↓
第 2 轮：Agent 精 grounding（聚焦马腿，强调边缘属性）
    ↓
融合 → PC-Critic 确认改善
```

对比 CO2IF 的 soft matching：一次性算完，错了就错了，没有修正机会。

### 3.3 从 soft matching 到 explicit grounding 的范式跃迁

这是本文档最核心的一个判断，用一张表说透：

| 维度 | CO2IF（soft matching） | AgentFusion（explicit grounding） |
|------|------------------------|-----------------------------------|
| 语义-空间关系 | 隐式、无根、自由匹配 | 显式、有锚、结构约束 |
| 空间结构 | 无（patch 自由匹配） | 有（region 硬边界） |
| 迭代性 | 一次性 | 闭环可修正 |
| 可验证性 | 无 ground truth | 可用物理一致性验证 grounding 对不对 |
| 载体 | 前馈网络 | Agent（决策者） |

一句话：**我们把"语义↔空间的对齐"从网络内部的隐式 soft matching，抬升为 Agent 外部的显式 grounding 决策。** 这是范式级的跃迁，不是模块替换。

---

## 四、创新点的深化与重构

基于「粒度不对称 + Grounding」这个新洞察，创新点体系需要**重排**。之前的九点创新仍然有效，但核心叙事变了。

### 4.1 创新点重排（新叙事下的定位）

| 编号 | 创新点 | 在新叙事中的角色 |
|------|--------|------------------|
| **I0**（新增，核心） | **Grounding-then-Fuse 范式**：显式语义落地作为融合前置 | 统摄全局的范式主张 |
| I1 | Agent 在回路的自适应语义引导 | grounding 的执行者 |
| I2 | 因果语义分解（material/illumination/geometry） | grounding 之后的属性精化 |
| I3 | 物理一致性测试时优化 PC-TTO | grounding 的验证器（grounding 错了物理会惩罚） |
| I4 | 语言作为传感器不变先验 → 跨域泛化 | grounding 的跨域价值 |
| I5 | SGA：区域结构约束下的软指派 | grounding 的落地算子 |
| I6 | ICMamba：指令条件 Mamba | 融合骨干 |
| I7 | BREM：区域×波段调制 | grounding 结果注入融合的通道 |
| I8 | 闭环迭代 + 自适应计算 | 可迭代 grounding 的流程 |
| I9 | GRPO + 物理正则化奖励 | 把 grounding 策略训成优化器 |

### 4.2 新增核心创新 I0：Grounding-then-Fuse 范式

**陈述**：HS/MS 融合中的语义引导，应从"隐式 soft matching"重构为"显式 grounding 前置"。

**为什么是范式级**：
- 它改变了"语义如何进入融合"这件事的**结构**，而不只是换一个对齐算法；
- 它把视觉-语言领域成熟的 grounding 任务，首次系统性地引入 HS/MS 融合；
- 它给"语义先验"补上了它一直缺的"空间锚"。

**可证伪**：去掉 grounding（退回 soft matching / 静态全局文本），指标应显著掉。这是 I0 的消融。

### 4.3 新增创新：Grounding 置信度 → Agent 决策依据

grounding 不是非黑即白，是有置信度的。Agent 的决策应该**利用这个置信度**：

```
grounding 结果： (region r, attribute a, confidence c)
        │
        ├── c 高 → 直接按 grounding 注入语义
        └── c 低 → 触发 Agent 重新感知 / 请求更细粒度 / 降低该语义的权重
```

这让 Agent 的决策有了**不确定性感知**——它知道"马"定位得很准、但"白板上的数学公式"这个细纹理属性定位得不那么准，于是对后者谨慎、对前者大胆。这是 CO2IF 完全没有的。

### 4.4 新增创新：多粒度分层 Grounding

一句话的文本 token 有不同粒度：
- **词级**："brown"（属性）
- **短语级**："brown horse"（物体 + 属性）
- **句级**："a brown horse and a striped man stuffed toy are displayed..."（全局场景）

对应地，grounding 应该**分层**：

```
句级 → 全局场景/光照 grounding（整图氛围）
短语级 → 物体区域 grounding（马在哪、玩偶在哪）
词级 → 属性 grounding（"brown"作用在马区域、"striped"作用在玩偶区域）
```

这恰好和 ICMamba 的 U 形多尺度结构天然对齐：深层用句级 grounding、浅层用短语/词级 grounding。多粒度不是噱头，是**和网络结构对齐的必然分层**。

### 4.5 Grounding × 物理一致性 的耦合（最硬的一步）

这是把 I0 和 I3 焊在一起的关键洞察：

**grounding 错了，物理一致性会惩罚。** 因为如果 Agent 把"马"这个 grounding 错误地锚定到玩偶的区域，那么它据此注入的语义（马的材质属性）会引导融合往错误方向走，结果 `Ẑ` 的光谱/空间一致性（`‖Ẑ@SRF − Y‖`、`‖(Ẑ⊗K)↓ − X‖`）会变差。

反过来：**物理一致性可以作为 grounding 的无监督验证信号。** 测试时没有真值 Z，但 X、Y 是有的，物理一致性算得出来。Agent 可以：

```
发 grounding → 融合 → 算 L_phys → 若 L_phys 变差，说明 grounding 可能错了 → 修正 grounding
```

这把"grounding 质量"和"物理一致性"绑定成一个可优化的闭环，让 grounding 从一个"凭语义直觉"的行为，变成"被物理规律校验"的行为。这是本文最硬的创新点，因为它让 grounding **在测试时也能自我验证**。

---

## 五、模块的深化设计（带公式）

### 5.1 Grounder（语义落地器，新增核心模块）

**输入**：HR-MSI 场景（经视觉编码）+ 文本观测（可选，测试时可无文本或由 Agent 自生成）。

**输出**：grounding 集合
```
G = { (r_k, a_k, c_k) }_k
   r_k ∈ R^{H×W}   : 第 k 个区域的软掩码（soft mask，可导）
   a_k ∈ R^B        : 该区域的属性嵌入（从文本 token / VLM 提取）
   c_k ∈ [0,1]      : grounding 置信度
```

**实现**：冻结 Grounding DINO / SAM 做区域提议 + CLIP 做短语-区域匹配打分，或用 VLM 直接输出 referring expression 的 bounding box。轻量可训头把 region proposal 转成可导 soft mask。

### 5.2 Grounding 置信度估计器

```
c_k = σ( MLP( [ sim(CLIP_text(a_k), CLIP_vis(r_k)), IoU(r_k, proposal_k), 语义一致性 ] ) )
```
- 文本-区域相似度：属性嵌入和区域视觉特征的 CLIP 相似度；
- IoU/重叠度：区域和检测 proposal 的重合度；
- 语义一致性：该区域内部 patch 的视觉特征方差（方差大 → 可能混入多物体 → 置信度低）。

`c_k` 直接喂给 Agent，作为决策依据（4.3）。

### 5.3 分层 Grounding → ICMamba 对接

ICMamba 的 U 形结构，按尺度接入不同粒度的 grounding：

```
Encoder（HR-MSI 条件，逐步下采样）：
  深层（全局）  ← 句级 grounding（全局光照/氛围）
  中层          ← 短语级 grounding（物体区域）
  浅层（高分辨）← 词级 grounding（属性）

Decoder（Agent 指令条件）：
  逐层接收对应粒度的 grounding 指令嵌入 E_g
```

### 5.4 PC-Critic 作为 grounding 验证器

物理一致性损失（无真值、测试时可算）：

```
L_phys(Ẑ; X, Y) = ‖Ẑ @ SRF − Y‖₁ + λ‖(Ẑ ⊗ K) ↓_s − X‖₁
```

**训练时**：作为正则项 + 奖励分量。
**测试时**：作为 grounding 的无监督验证信号。Agent 在每轮 grounding 后读 `ΔL_phys`：
- `ΔL_phys < 0`（一致性改善）→ grounding 大概率对，继续；
- `ΔL_phys ≥ 0`（一致性变差）→ grounding 可能错，Agent 修正或降低该语义权重。

### 5.5 完整闭环（整合）

```
┌─────────────────────────────────────────────────────────┐
│  输入：HR-MSI Y，LR-HSI X（测试时无真值 Z，无文本时 Agent 自生成）│
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  Grounder：语义落地    │  ← 显式 grounding（I0）
              │  产出 (r_k, a_k, c_k)  │
              └───────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  F-Agent：读 c_k 决策  │  ← 置信度感知（4.3）
              │  发指令 E + 区域掩码    │
              └───────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  SGA + ICMamba + BREM │  ← 融合主干
              └───────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  重建 Ẑ               │
              └───────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  PC-Critic：算 L_phys │  ← 无监督验证（I3）
              └───────────────────────┘
                          │
              ΔL_phys < ε ? ──否──► 回 Grounder 精修（最多 T 轮）
                          │
                          是
                          ▼
                   输出 HR-HSI Ẑ
```

---

## 六、与已有创新的关系（不重复、不冲突、清晰分层）

为避免文档之间打架，这里明确分层：

| 层级 | 内容 | 载体 |
|------|------|------|
| **洞察层**（本文档新增） | 粒度不对称、Grounding 缺失 | 动机，写引言 |
| **范式层**（本文档新增） | Grounding-then-Fuse、可迭代 grounding | 核心贡献 I0 |
| **模块层**（本文档新增 Grounder，其余沿用） | Grounder、置信度估计、分层 grounding | method |
| **机制层**（前两份文档） | SGA、ICMamba、BREM、PC-Critic、因果分解 | method 细节 |
| **训练/验证层**（前两份文档） | GRPO、物理正则化、跨域泛化、消融 | 实验 |

三份文档的关系：改造方案（怎么换）→ 深化（动机+创新矩阵）→ 本文（最深的动机洞察 + 范式升级）。本文档不推翻前两份，而是在它们之上加了一层更根本的论证，并把 Grounder 作为新模块补进架构。

---

## 七、实验设计深化（证明 Grounding 不是装饰）

新增三组专为 I0 设计的实验：

**实验 1：Grounding 必要性**
- full（有 Grounder）vs w/o Grounder（退化为 CO2IF 式 soft matching）vs 静态全局文本。
- 预期：有 Grounder 显著优于 soft matching，soft matching 又优于纯静态文本。
- 这条直接证明"补上 grounding"是真收益。

**实验 2：Grounding 置信度的价值**
- Agent 用 c_k 做决策 vs Agent 忽略 c_k（平等对待所有 grounding）。
- 预期：用置信度的版本在"难 grounding 样本"上（多物体、遮挡、细纹理）优势更明显。

**实验 3：Grounding × 物理一致性的耦合**
- 测试时开启"物理验证 grounding"闭环 vs 关闭（只前向）。
- 跨传感器测试（换 SRF）：看"物理验证 grounding"是否带来更强的鲁棒性。
- 这是证明 I0 和 I3 耦合有效的最硬证据。

**实验 4：多粒度 grounding 消融**
- 只句级 / 只短语级 / 只词级 / 全层 → 看每层的独立贡献。

---

## 八、写作要点（引言如何引入这个洞察）

引言逻辑链（升级版，把本文档的洞察嵌进去）：

1. **问题**：HS/MS 融合是病态逆问题，细节重建难。
2. **图像模态天花板**：细节由语义成因决定，图像只见结果。
3. **语言可补**：语言是语义成因的压缩（继承 CO2IF 的可借鉴洞察）。
4. **但 CO2IF 补得不牢**：它让空间盲的文本去匹配语义盲的 patch，是无根桥接，必然 fuzzy（本文档核心洞察）。
5. **缺失的一环是 grounding**：语义要落地到区域，才有"锚"。
6. **Agent 是 grounding 的天然载体**：grounding 是决策，可迭代、可验证。
7. **物理一致性让 grounding 在测试时也能验证**：闭环自洽。

贡献列表（4 条，聚焦）：

1. 提出 **Grounding-then-Fuse 范式**，把语义引导从隐式 soft matching 重构为显式 grounding 前置（I0）。
2. 提出 **Agent 在回路**执行可迭代、置信度感知的 grounding，动态决定语义注入（I1 + 4.3）。
3. 提出 **物理一致性测试时优化 PC-TTO**，让 grounding 在测试时可用无监督信号自我验证（I3 + 4.5）。
4. 提出**多粒度分层 grounding + 因果语义分解**，让语义按句/短语/词分层，并映射到材质/光照/几何物理因子（4.4 + I2）。

---

## 九、风险与边界（诚实预判审稿人质疑）

1. **"Grounding 模块是不是借外力？"** —— 我们用冻结的 Grounding DINO/SAM/CLIP 做 grounding，审稿人可能说"你只是接了个现成检测器"。应对：强调**贡献不在 grounding 本身，而在"把 grounding 变成融合的可迭代决策 + 用物理一致性验证它"这个闭环**。grounding 是成熟工具，闭环才是我们的新东西。

2. **"测试时没有文本怎么办？"** —— 真实部署可能没有 caption。两条路：① Agent 自己从 HR-MSI 生成场景描述（VLM 图生文）；② grounding 直接建立在 VLM 的视觉问答上，不需要显式文本。需在 method 里写清"文本可选、可由 Agent 自生成"。

3. **"物理一致性惩罚 grounding 错"这个逻辑对不对？** —— 需要谨慎：L_phys 变差可能不是 grounding 错，而是融合网络本身的问题。应对：用消融隔离——固定融合网络、只变 grounding，看 L_phys 的变化是否和 grounding 质量相关。

4. **"多粒度 + 因果分解 + grounding 是不是堆料？"** —— 有堆料风险。应对：坚持"每个模块都能被单独关掉并掉分"的证伪纪律，且写作时核心贡献只报 4 条，其余进 method。

5. **"Grounder 增加推理开销"** —— grounding 前向有成本，但换来的是更准的语义注入 + 测试时自修正。需报告开销，并用"自适应停止"证明闭环不是无限烧算力。

---

## 十、最终收敛（一段话版本）

> CO2IF 的裂缝在根部：它让「空间盲的文本」和「语义盲的 patch」做无根桥接，所以 fuzzy 是结构必然。我们的改造不是换算法，而是补范式——**引入 Grounding，让 Agent 把概念显式锚定到区域，先落地、再融合，并用物理一致性在测试时验证落地对不对**。这样一来，语义引导从"网络内部的黑箱软匹配"变成"Agent 外部的可迭代、可验证、被物理规律约束的决策过程"。这才是真正站得住的原创，而不是换皮。
