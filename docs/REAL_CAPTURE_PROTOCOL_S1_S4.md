# 物理实拍采集规范：`D435i` / `D405` `S1–S4` 前瞻性验证（截止：`2027-01-07`）

> **目的**：为 IEEE T-RO 稿件提供独立、可复现、严格防泄漏的物理相机实拍验证（**前瞻性评估**，严禁事后调参）。所有算法权重、阈值与提交版本号在采集前**冻结**（`vnext/v5 @ fa89da6`，核心 `cc58fa2`）。

---

## 1. 硬件与采集参数

| 场景 | 相机型号 | 分辨率 / 帧率 | 工作距离 | 对象 / 关键设计 | 独立采集组数 |
|---|---|---|---|---|---|
| **`S1`** | Intel RealSense **D435i**（固定俯斜） | `640×480 @ 30 Hz` | `0.45–0.75 m` | `K=2`（`040_large_marker`, `003_cracker_box`）+ 移动遮挡板扫过与重现 | **3 次独立 take** |
| **`S2`** | Intel RealSense **D435i**（固定俯斜） | `640×480 @ 30 Hz` | `0.45–0.75 m` | `K=4` 多目标桌面对向交互与局部互遮挡（`005/006/008/021`） | **3 次独立 take** |
| **`S3`** | Intel RealSense **D405**（腕部近距移动） | **`848×480 @ 30 Hz`** | **`70–120 mm`** | 近距精密件（`040_large_marker` + 阶梯金属/哑光件），手持/机械臂平稳扫掠 | **3 次独立 take** |
| **`S4`** | Intel RealSense **D435i**（固定俯斜） | `640×480 @ 30 Hz` | `0.45–0.75 m` | **2 个外观完全相同的圆柱体/马克笔**，记录 **5 种曝光条件**（见 §4） | **3 次独立 take** |

- **必选设置**：RGB 与 Depth **硬件对齐**（`align_to_color`），关闭自动曝光/自动白平衡跳变（录制前锁定），保存原始 `16-bit PNG` 深度（单位 `mm`）与 `JPG (q=95)` RGB。
- **背景要求**：铺设高对比度非重复纹理工作垫（如绿色切割垫+随机记号），**避免纯色白桌**。

---

## 2. 独立真值与严格标记隔离规则（Zero-Leakage）

1. **刚性偏置标记（Rigid-Offset Marker）**：在目标物或载台一侧通过刚性支架固定 ArUco/AprilTag 标记板（标定已知刚体变换 `T_obj_marker`）。
2. **强制遮罩隔离**：**在送入任何跟踪器之前，必须将标记板区域在 RGB 与 Depth 上同时置零/掩码剔除**（保存 `tracker_exclude_mask/`），确保跟踪器**看不到**标记板纹理与深度！
3. **仅首帧初始化**：跟踪器仅接收 `t=0` 帧的 `t0_masks/obj_{i}.png`；**`t >= 1` 零 GT、零人工修正、零重新初始化**。
4. **独立帧率与时间对齐**：记录相机硬件时间戳 `timestamps.csv`（ms）；若启用独立外部动捕/标记参考，需先完成时间同步与手眼标定并在 `intrinsics.json` 记录 `calibration_rms_mm`。

---

## 3. 目录结构（与 `benchmarks/eval_real_s1_s4.py` 一一对应）

```text
<real_root>/
  manifest.json                    # {"source": "real_realsense_d435i_d405", "scenes": {...}}
  S1/take_01/ ... take_03/         # 每次独立 take 单独子目录（也兼容单 take 平铺 S1/）
    intrinsics.json                # K (3x3), width, height, fps, z_range_m, objects[], camera_model
    timestamps.csv                 # frame_idx,timestamp_ms
    rgb/000000.jpg ...
    depth_mm/000000.png ...        # uint16, mm, 已对标记板掩码置零
    t0_masks/obj_0.png ...         # 仅 t=0 帧二值掩码 (0/255)
    tracker_exclude_mask/000000.png# 可选：每帧标记板排除掩码 (255=排除)
    gt_poses.npz                   # gt_poses_cam (N, K, 4, 4), K (3, 3), valid_gt (N, K)
    eval_pts_0.npy ...             # 目标物表面评估点云 (M, 3), 单位 m
    obb_0.npy ...                  # 紧凑 OBB 八角点 (8, 3), 单位 m
  S2/take_01/ ... take_03/
  S3/take_01/ ... take_03/
  S4/take_01/ ... take_03/
```

---

## 4. `S4` 五条件曝光去重实验 ID（防置信度虚假膨胀）

每组 `S4/take_XX` 需对同一物理场景记录并标注以下 **5 种条件**：

| 条件 ID | 含义 | 目的 |
|---|---|---|
| `orig` | 原始观测序列 | 基准参考 |
| `dup_4x` | 同一帧精确重复 `4×`（完全相同像素/曝光组 ID） | 验证**重复帧去重**不造成虚假高置信 |
| `derived_4x` | 同一观测经轻度裁剪/JPEG重编码衍生 `4×`（同源曝光 ID） | 验证**同源衍生去重** |
| `fresh_4x` | 4 次**真正独立的新帧**（不同采集时刻/视角/曝光 ID） | 证明有效新证据仍正常提升覆盖率与置信 |
| `dedup_off` | 关闭去重控制组（在 `dup_4x` 上运行） | 对比展示去重关闭时的虚假膨胀 |

---

## 5. 冻结阈值与前瞻性评估规则

- **冻结提交**：`vnext/v5 @ fa89da6`（核心 `cc58fa2`，`use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, seed=2026, warn_only=False`）。
- **禁止行为**：**禁止**在看到 `S1–S4` 实拍结果后修改置信门控、阈值、`tau`/先验或重训参数。若发现新失效模式，仅允许在论文中如实披露并归档。
- **核心报告指标**：
  - `S1/S2`：`A0` / `A1` / `A8` 实际已提交耐久写入中 **`>5 mm` 误差比例**、**错目标写入数**、最长拒写帧数、**相对 `A0` 唯一 `2 mm` 表面覆盖保留率（目标 `>= 80%`）**、以及 `A8 == A0` 实时位姿完全一致校验；
  - `S3`（D405 `848×480 @ 30 Hz`，`70–120 mm`）：**运动补偿 ON vs OFF**（同帧回放）的 `ADD / ADD-S`、无效深度比例、`P95` 延迟、丢帧数与输出滞后；
  - `S4`：5 条件下的有效曝光计数、置信度/写入接受率与误合并次数。

---

## 6. 一键回放命令（录制完成后直接运行）

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 \
  python3 benchmarks/eval_real_s1_s4.py \
    --data-root /path/to/real_s1_s4_20270107 \
    --out-dir results/real_s1_s4_eval \
    --render-videos
```

**截止日期：`2027-01-07`**（完成后将直接填入 IEEE T-RO 实拍章节 `[PENDING REAL S1–S4]` 占位表格）。
