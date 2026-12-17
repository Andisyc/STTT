# STTT 讨论会话交接文档（2026-12-10）

> 本文档用于将当前讨论 Agent 的全部上下文、实验事实、理论推导与未决问题完整交接给下一任 Agent。
> **当前光标**：最新两项 Planner 方案与 5 个待核对疑问已写入 [sttt-discussion-board.md](sttt-discussion-board.md#L3430-L3474)。**下一步先读执行 Agent 对该条目的回复，再与用户继续讨论定案；在用户明确批准前，不改代码、不跑实验、不新建 git 分支。**

---

## 一、角色边界与用户偏好（接手必读）

### 1. 协作分工
- **本会话角色**：讨论 Agent（负责理论分析、方案设计与审查），通过 [sttt-discussion-board.md](sttt-discussion-board.md) 与独立的**执行 Agent**协作。
- **仓库约束**：参见根目录 [AGENTS.md](../AGENTS.md)。始终用 `uv run`；未经明确授权不编辑生产代码、不跑训练/仿真、不建 git 分支。

### 2. 用户的科研风格（严格遵守）
- **回到教材找唯一正解**：用户极度反感“先试 A、不行再补 B”的切片式/临时方案、过度谨慎的无效对照实验、以及脱离整体理论的补丁堆叠。
- **用户背景**：用户本人是 **OAT（CVPR 2027）** 的作者，对 PAD、FADA、OAT 非常熟悉，无需泛泛复述这三篇工作的基本介绍。

### 3. 用户的解释与排版偏好（高频雷区，务必遵守）
- **简化公式写法**：严格参照 `/Users/chengyuxuan/ArtiIntComVis/HTMLDemo/STTT_Demo/index.html#L380-L388`（第 5 页）的精简风格（如 `½ ‖e + Jd‖_W² + λ L_keep + (γ/2) ‖d‖²`），不要堆砌多层嵌套下标和复杂集合符号。
- **简化但不压缩信息**：不能只抛出一个简写名（如 `L_anchor`、`M`）就结束；必须把公式每一项拆开，按顺序逐个写清每个符号的输入来源、计算动作和物理意义。
- **不用无关比喻**：禁用“弹簧、螺丝、荒野、滤波器”等脱离任务的修辞，直接用机器人当前任务里的具体场景和数字举例。
- **清爽排版**：多用短列表、空行和清晰小节，**禁止把文字挤成大段密集文字块**；删掉重复和历史插话。
- **相关 Skill**：涉及概念解释时，参考 `human-control-protocol`（含 `references/concept-explanation.md`）、`theory-formulation`、`research-significance`、`profleo`；注意排版上**用户偏好的短列表清爽格式优先于大段散文格式**。

---

## 二、任务背景与最终目标

- **平台与配置**：Unitree G1（29 DoF），3 kg 偏载，1.5 Hz，seed 0。
- **控制器结构**：
  - `FADAPlanner`（3 层 Transformer Encoder，输入 30 步本体历史 `h` 与 3 维速度指令 `c`，输出 66 维全身参考轨迹 `S_predict`），使用 Q/V LoRA（约 12,000 参数）在线微调。
  - `OAT Tracker`（IDM）：冻结（已适应底层执行）。
  - `LatentWorldModel`（0 kg 预训练 `best.pt`）：在线 LoRA 校准，输入实际动作、本体观测与 SLAM 位移/转角，预测 3 维宏观运动变化。
- **目标**：零域随机化（zero-DR）的**纯在线持续适应（路线 A，与 OAT 一致）**，同时在冻结三圈闭合 `gerono_reference` 上达到或超越 `08_paired original` 的视觉质量与精度（RMSE `1.01 m`、圈末偏移 `0.97 m`），且跨 `original` 和 `shift26` 顺序稳定，方法收敛到 1–3 个核心设计点。

---

## 三、关键实证数据与已证伪路线（不要重复踩坑）

### 1. 五组核心基准与决定性实证

| 证据来源 | 关键数据 | 核心结论 |
|---|---|---|
| **`08_paired` 源码审计**<br>(`outputs/gerono/08_paired/20261205_072235/`) | `original` 冻结三圈：`1.01 m` RMSE / `0.97 m` 圈末 / `+45.98°`（观感最好）；`shift26` 失败：`2.74 m / +394.34°` | `original` 成功因为保留 `[1,1,1]`、35 步小漂移（`||lora_B|| = 0.435`）、14 次拒步、18 弯道槽位；`shift26` 失败因为缺 WM 覆盖防遗忘 + 40 拍开环漂移 |
| **四臂 `Δcmd` 对照**<br>([four_arm_summary.json](../outputs/sttt_dynamic_ff_v1/four_arm_summary.json) · [model.json](../outputs/sttt_dynamic_ff_v1/model.json)) | `ff`（全耦合 3×3 动态 `Δcmd`）修好了 `x`（Gerono `0.0408`、mixed_steps `0.0513` 最优），但 `unseen` 上 `y: 0.1271` 是 `sttt`（`0.0491`）的 **2.6 倍**、`yaw: 0.2208` 是 `sttt`（`0.1108`）的 **2.0 倍**，且 `12.4%–13.8%` 触顶限幅 | **仅靠 0 kg 3 维指令流形（`Δcmd` 或纯 `P_ref` 差分）修不好 3 kg 转向与侧移解耦**，必须借助 WM 在 66 维全身轨迹中修改流形外自由度 |
| **`w54_57` 同起点对照**<br>([board#L915-L923](sttt-discussion-board.md#L915-L923)) | 同一 Planner 改动：0 kg WM `−0.82 mm / +0.435°`（双反）；校准 WM `+8.81 mm / −0.192°`；MuJoCo 实测 `+1.21 mm / −0.209°` | **在线 WM 确实学到了 3 kg 新物理动力学**（把 0 kg 反号翻正，转角几乎精确），但前进收益仍高估约 **7–13 倍** |
| **`W286` 物理分支对照**<br>([board#L3048-L3062](sttt-discussion-board.md#L3048-L3062)) | 连续 40 拍 MuJoCo `+0.270°`（11–20 拍有真实闭环负反馈回弹 `−0.419°`）；4×10 拍重设 MuJoCo `+1.011°`（3.7×）；4×10 拍重设 WM `+1.169°`（**4.3×**）；跨边界传播预测态差 `+2.394°`（8.9× 且反号） | **4×10 拍分段重设 WM 抹掉了闭环阻尼，绝不能拿它算 40 拍历史防遗忘** |
| **`v24` 与刷新修复对照**<br>([board#L3269-L3325](sttt-discussion-board.md#L3269-L3325)) | 旧 `v24`（`gerono_reference`）：`2.53 m / +64.27°`，但视觉拖沓（前 4 s `20.69 cm/s`）；修复刷新（`tol=0.02` + 最新优先，池 32/32 健康）后第二圈掉速到 `11.41 cm/s`（21 个后退窗中 13 个 WM 误判前进），冻结第 3 圈 `73°` 倾倒（`||lora_B|| = 0.5787`） | 暴露了 `[0, 1, 1]` 的结构性缺陷：关掉 `x` 轴后无前进恢复力，`forward_stall_guard` 只能防单步预测掉速，无法拉回已丢失的前速；掉进低速区后 WM 甚至反号 |

### 2. 已明确证伪/废弃的做法（不要重复提议）
1. 多项式 D-Optimal 采点（`v16/v17`，只挤角落；已被 RBF `KernelCoveragePool` 替代）。
2. 无覆盖回放的在线 WM（`v14/v16`，遗忘左弯；已由 64 窗 WM 覆盖池修好）。
3. 40 拍开环 `wm_transport`（`v11–v18`，后 30 拍幻觉严重）。
4. 静态存储 `J_old` 参数零空间（`v19`，双线性 LoRA 离开切平面 15%–26%）。
5. 宽松锚定未修好的坏轨迹（`v20`，把早期欠转锁死）。
6. 纯 Planner 动作灵敏度 MIR 筛样（`v22`，被大转弯垄断，掉速跌倒）。
7. `refresh_slot` 判据混入瞬时 `self.velocity` + `kernel_farthest` 最老优先平局打破（`v21–v25`，导致 Lap 2 新片段被埋；已在 `trajectory_memory.py` 修为 `tol=0.02` + 最新优先，27 单测通过）。
8. `tol=0.25` 同指令刷新（导致链式吞噬，32 槽缩成 13/19 槽并打转跌倒）。
9. 校准用 `mixup_0kg_long`、冻结用 `gerono_reference` 的口径不一致（已从 `v24` 起统一为 `gerono_reference`）。

---

## 四、本会话完整的理论推演（避免下一任 Agent 重复兜圈）

### 1. 参考论文原文路径
- **PAD**：`/Users/chengyuxuan/Downloads/TTT/extracted_text/SELF-SUPERVISED POLICY ADAPTATION DURING DEPLOYMENT.txt`
- **FADA**：`/Users/chengyuxuan/OneDrive/Files-Embody/Sim2Real_Adaptation/extracted_text/2026 0626 FADA Few-Shot Domain Adaptation via Dynamics Alignment for Humanoid Control.txt`
- **OAT**：`/Users/chengyuxuan/ArtiIntComVis/CVPR2027/sec/`（重点阅读 `3_method.tex`、`4_experiments.tex`、`5_discussion_conclusion.tex`、`X_suppl.tex`）

### 2. 已经彻底想清的 6 条理论结论
1. **PAD / FADA / OAT 的共同理论主线 = 直接逆学习 / 自监督逆回归**：
   - PAD：观测偏移，冻结决策头，逆动力学对齐编码器。
   - FADA：**Hindsight Self-Supervision**（直接逆控制 `DIC`），换输入（实际状态 `Y_exec` $\to$ 实际动作 `a_exec`），在线化会陷入**表演性 / 自洽不动点（Perdomo et al., 2020）**。
   - OAT：**Corrective Pseudo-Label Self-Supervision**（固定预条件不动点迭代 / Feedback-Error Learning），保留规划输入 `Ŷ`，用冻结参考 `I_ref` 造靶 `ã = a + γ(I_ref(Ŷ) − I_ref(Y_exec))`；只要满足正定同向条件 $\rho(I - \gamma J_{F_\xi} J_{F_{\text{src}}}^{-1}) < 1$，就能不建前向模型收敛到新物理精确根。代数上 OAT 本身等价于 `∆ − ∆` 形态，不会陷入 FADA-TTT 的自洽稳点。
2. **为什么 STTT Planner 不能直接照搬 OAT，也不能写 `S_predict − S_real`**：
   - **近端教师 vs 远端教师（Jordan & Rumelhart, 1992）**：IDM 是近端问题（给定 66 维目标 $Y^*$ 追 29 维动作）；Planner 是**远端教师问题**（只给 3 维宏观误差 $e$，要改 66 维轨迹 $S$），数学上**不存在可直接读出的 66 维 `R_target`**。
   - **不能回归 `S_real`**：`S_real`（$Y_{\text{exec}}$）是经过冻结 Tracker + 3 kg 负载衰减后的下游身体状态，不是 Planner 发出的控制量；拿它当标签会反向削弱参考（例如发 30°/s 才走出 22°/s，教 `22°/s → S_real` 下次只会走出 16°/s）。
   - **不能用原始 66 维 WM 输入梯度捏造 `R_target`**：前向 WM 对 66 维状态的梯度违反 $\dot{q}=dq/dt$ 与混量纲，本质是对抗扰动；且单步 MSE 回归在链式法则下退化回原 `e + Jd`。
3. **为什么必须保留 WM**：
   - 符合用户 11 月 27 日初心（**纠偏 vs 配平**；WM 学的是持续存在的 `Action → 运动` 物理动力学，跨指令有效）。
   - `four_arm_summary.json` 与 `w54_57` 双重证明：0 kg 先验流形解耦不了 3 kg 转向与侧移，且 0 kg 预训练模型会猜反方向，在线 WM 确实能学到新负载动力学并翻正方向。
4. **为什么纯 3 维 `e + Jd` 也不够**：
   - 每 40 拍只有 3 个标量监督 12,000 个 LoRA 参数，严重欠定；
   - 过去关掉 `x` 轴（`[0,1,1]`）放任步态合法减速失速；打开 `x` 轴（`[1,1,1]`）又因 WM 高估 `x` 轴 7–13 倍导致一阶梯度爆冲；
   - 历史防遗忘错用了 4×10 拍重置 WM（`W286` 4.3× 放大）。
5. **为什么不能在参数空间零空间 $\ker(J_t)$ 里拉回 $\theta_0$**：
   - 当前右转 $J_{\text{right}}$ 的零空间有 11,997 维，之前修好的左转参数方向大概率落在 $\ker(J_{\text{right}})$ 里，参数空间拉回 $\theta_0$ 会直接把已修好的左转洗回 0。**锚定必须写在函数/输出空间，而不是参数空间。**
6. **为什么锚定目标必须是单调最优 `S_best`（不能二值拆成 `S_good` / `S_0`）**：
   - 用户敏锐指出：如果只分“达标用 `S_good`、没达标用 `S_0`”，一段**修了一半**的弯道（如从欠转 10° 修到 3°）在修别的弯道时会被拉回 `S_0`（10°），导致已有进度白费。
   - 统一为单调历史最优 **`S_best`** 即可一次解决所有情况：未访问/比原厂差保持 `S_0`；只要实测误差变小（无论修了一半还是彻底达标），就更新为本次实际发出的 `S_exec`。

---

## 五、当前已收敛的最新方案（已写入留言板）

详见 [sttt-discussion-board.md#L3430-L3474](sttt-discussion-board.md#L3430-L3474)。按 `index.html` 第 5 页风格：

- **加权形式**：
  $$L_{\text{planner}} = \tfrac{1}{2}(e + Jd)^\top M(e + Jd) \;+\; \lambda \cdot \text{mean}\bigl(\|S_{\text{new}} - S_{\text{best}}\|^2\bigr)$$
- **等价约束形式（应对 3 维与 66 维跨量纲问题）**：
  $$\min_{d}\;\; \tfrac{1}{2}(e + Jd)^\top M(e + Jd) \qquad \text{s.t.}\quad \text{mean}\bigl(\|\tilde{S}_{\text{new}} - \tilde{S}_{\text{best}}\|^2\bigr) \le \delta$$

逐项说明：
1. **第一项 $\tfrac{1}{2}(e + Jd)^\top M(e + Jd)$（仅当前工况，3 维，WM 唯一出场处）**：
   - `e = y_real − y_cmd`：SLAM 实测三轴误差，**前进、侧移、转角三轴全开**。
   - `Jd`：校准 WM 穿过 Planner 对 LoRA 参数改动 `d` 的三轴灵敏度（`ŷ_WM(新输出) − ŷ_WM(旧输出)` 的一阶展开）。
   - `M = (J Jᵀ + λ₀ I)⁻¹`（3×3 矩阵）：自动解耦三轴；把 WM 高估 7–13 倍的前进轴从放大步长反转为缩小 1/13（保守缓步）；`λ₀ I` 防止低灵敏度轴求逆发散。
2. **第二项 $\text{mean}(\|S_{\text{new}} - S_{\text{best}}\|^2)$（记忆池其余工况，66 维，全程不用 WM）**：
   - `S_new`：池里其余工况 `(h, c)` 经当前正在更新的 Planner 算出的 66 维新轨迹。
   - `S_best`：该工况至今实测误差最小的那次 66 维轨迹（未访问/变差保持 0 kg 原厂 `S_0`，修了一半或达标单调更新）。
   - 解决 3 维改 12,000 维欠定（提供 $M \times 66$ 维密集约束）、防止遗忘且保留半程进度、彻底脱离 4×10 拍历史 WM（根除 `W286` 4.3× 失真）。

---

## 六、待执行 Agent 核对的 5 个开放疑问 & 下一步

以下 5 个问题已同步至 [sttt-discussion-board.md#L3463-L3474](sttt-discussion-board.md#L3463-L3474)，等待执行 Agent 回复：

1. **3 维与 66 维的结合与量纲**：用户明确指出两项跨单位直接 `+ λ` 相加不自然。66 维按各通道标准差归一化后，采用**硬上限约束 `δ`**（替代旧版无锚点的单步 `reference_limit`），还是加权相加，哪种在现有求解器里更稳、少超参？
2. **`S_best` 的三轴变好判据**：如何防止“转角从 10° 缩到 3°、但前进掉了 5 cm”这种靠减速换转向的伪改善被写进 `S_best`？
3. **第一圈前 20 秒“未访问工况的 `S_0`”来源**：刚起步只走过右弯时，记忆池里还没有左弯和直行的 `(h, c)`；是否需要轻量预填充少量 0 kg 标称工况作 `S_0` 锚点，还是有更简洁的做法？
4. **`M = (J Jᵀ + λ₀ I)⁻¹` 在已有日志/checkpoint 上的离线数值核对**：三轴全开下 `J` 的实际行范数比、`J Jᵀ` 条件数、`λ₀` 尺度，以及在 `w54_57` 场景下是否真能既稳住前进又给准转向？
5. **旧补丁清理范围**：确认若该两项框架成立，能否整体移除 `axis_weights=[0,1,1]`、`4×10 拍历史 WM 回放`、`history_yaw_guard`、`forward_stall_guard`，回归极简结构。

### 下一任 Agent 接手后的第一步
1. 先读取 [sttt-discussion-board.md](sttt-discussion-board.md) 末尾（3474 行之后），查看执行 Agent 是否已回复上述 5 个疑问；
2. 用**清爽短列表排版 + 拆开的简化公式**向用户解读执行 Agent 的反馈，与用户一起敲定这 5 个设计细节，再决定是否授权执行 Agent 做最小离线验证或实现。
