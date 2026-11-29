# 《阿尔卑斯圣诞小镇渐醒》Google Colab ComfyUI 写实转制制作计划（200 CU/月预算版）

本计划配合本目录下的完整资产包（`colab_v2v_pack/`）执行，目标是在 **200 CU/月 Colab Pro 预算内**，把 `alpine_christmas_awakening_v3_75s_30fps.mp4` 转制为 **ARRI 电影写实画风**，同时 **100% 锁死 75 秒五幕零穿墙镜头与毫秒级“极限卡点”节奏**。

---

## 一、预算与机型规划（200 CU/月完全够用）

| 阶段 | 操作内容 | Colab 推荐硬件 | 预计耗时 | 预计消耗 CU |
|---|---|---|---|---|
| **环境与模型缓存** | 首次下载 `Wan 2.1 VACE` + `UMT5-XXL` + `VAE` 到 Google Drive | 临时 CPU / L4（~1.7 CU/h） | 20–30 分钟 | **~1 CU** |
| **Phase A 样片验证** | 先跑 `chunk_00`（`0.00s–5.06s` 开场 8 街灯+花环），检查写实度与卡点 | A100 40GB（或 L4 试跑 `1.3B`） | 8–12 分钟 | **~1–1.5 CU** |
| **Phase B 17 段接力重绘** | `chunk_00..chunk_16`（每段 `832×480`、`81` 帧 @ `16fps`，重叠 `9` 帧，上一帧尾帧驱动下一段首帧） | **A100 40GB (`14b_fp8`)** *(或 L4 `1.3b`)* | A100 ~2.5–3.5 小时 *(L4 `1.3b` ~2–3 小时)* | A100 **~16–24 CU** *(L4 `1.3b` **~4–6 CU**)* |
| **Phase C 拼接 + 卡点锁死** | 重叠区余弦融合 + `30fps 720p/1080p` 升频 + 叠加 `emit_pass_75s_30fps.mp4` + 合入无损主音轨 | CPU / 本地 Mac 均可（推荐下载 `outputs/` 回本地 Mac 零 CU 合成） | 1–2 分钟 | **0–0.2 CU** |
| **总计（含 1 次调参重跑余量）** | — | — | 约 3–4 小时 | **约 20–35 CU（占月额度 10%–18%）** |

> **极度省 CU 建议**：第 1 轮先在 A100 上开 `14b_fp8` 跑通 Phase A（仅 1–1.5 CU）确认效果；全部 17 段完成后，**直接把 `outputs/` 下载回本地 Mac**，在本地零 CU 运行 `stitch_and_beatlock.py` 反复微调 `--emit-weight`（`0.15..0.30`）直到满意！

---

## 二、目录结构与上传说明

请把 `/Users/luca/OpenMontage/projects/alpine-christmas-awakening/colab_v2v_pack/` 整个目录上传到 Google Drive 的 **`MyDrive/alpine_christmas_v2v/`**：

- `Alpine_Christmas_ComfyUI_Colab_V2V.ipynb`：Colab 一键运行 Notebook（用 Google Colab 打开即可）
- `chunks_manifest.json`：17 段切片的时间轴、重叠帧数、分段五幕提示词锁定表
- `chunks/`：`chunk_00_rgb.mp4 .. chunk_16_rgb.mp4` 与 `chunk_00_depth.mp4 .. chunk_16_depth.mp4`（均已精确锁死 `832×480`, `16fps`, `81` 帧）
- `passes/`：
  - `depth_75s_30fps.mp4`（Blender 真实透视深度视差通道）
  - `emit_pass_75s_30fps.mp4`（Blender 纯黑底自发光灯光 + 柔和星芒通道，用来 100% 锁死每一次鼓点瞬亮）
- `style_refs/`：5 张 Cycles 1080p 关键帧参考图
- `audio/`：`brass_gear_rhapsody_master.wav`（无损 74.92s 主音轨）
- `workflows/wan_vace_depth_v2v_api.json`：ComfyUI API 工作流（含 `TrimVideoLatent` 精确对齐 `81` 帧输出）
- `scripts/colab_batch_v2v.py`：支持断线自动续跑（跳过已完成的 `chunk_XX_ai.mp4`）与前段尾帧链式参考注入的批处理脚本
- `scripts/stitch_and_beatlock.py`：余弦跨段融合 + `Emit Pass` 卡点叠加 + 音画合音工具（Colab 与本机 Mac 通用）

---

## 三、卡点不漂移的三重保障机制

1. **几何与结构锁死（`Z-Depth` + `RGB` 混合控制 `0.70*Depth + 0.30*RGB`）**：Wan 2.1 VACE 同时看到每一帧房屋树枝的精确深度轮廓以及 3D 原视频里哪一帧灯亮了、哪一帧还暗着。
2. **一镜到底跨段防漂移（尾帧链式参考）**：`colab_batch_v2v.py` 在生成 `chunk_i` 时，自动抽取 `chunk_{i-1}_ai.mp4` 的最后一帧作为 `WanVaceToVideo` 的 `reference_image`，同时重叠区做 `9` 帧（`0.5625s`）余弦交叉叠化。
3. **毫秒级鼓点双保险（`emit_pass_75s_30fps.mp4` Screen 叠加）**：`stitch_and_beatlock.py` 将 Blender 导出的纯灯效层以 `0.22` 透明度 `Screen` 叠加回 AI 写实成片，保证开场 8 盏街灯、花环、窗灯、圣诞树螺旋和结尾光浪的启动时刻 **与原片完全同帧**。

---

## 四、常用调参参考

- **觉得写实度还不够、想让 AI 多改一点材质纹理**：把 `--control-source` 保持 `rgb_depth_blend`，将 `--vace-strength` 从 `0.90` 略降至 `0.78–0.82`。
- **觉得 AI 把暗着的花环提前“脑补亮了”**：保持 `--control-source rgb_depth_blend` 并把 `--vace-strength` 提到 `0.95`，同时将 `--emit-weight` 从 `0.22` 提高到 `0.30`。
- **想输出 1080p 终版**：运行 `stitch_and_beatlock.py --width 1920 --height 1080 --emit-weight 0.22`。
