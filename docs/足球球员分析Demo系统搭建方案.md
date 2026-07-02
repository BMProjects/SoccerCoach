# 足球球员分析 Demo 系统搭建方案

> **目标**：输入一段标准比赛视频 → 输出球员分析与(演示性)预测 → 用一个 Web 看板向甲方展示。
> **读者**：负责落地的工程/算法团队 + 本地智能助手(coding assistant)。
> **原则**：重度复用开源、离线批处理产出 JSON、前端只负责渲染；CV 不重复造轮子，自建力量投在展示层与可解释性上。

---

## 0. Demo 定位与边界(先对齐，避免翻车)

**能演示、且技术可靠的部分(放心展示)：**
- 球员检测 + 多目标追踪 + 队伍归属 + 球衣号码
- 2D 战术小地图(minimap，由场地校准/homography 得到)
- 每名球员的**体能指标**：跑动距离、最高速度、冲刺次数、热区图(heatmap)
- 持球动作的**价值量化**(简化版 xT / VAEP)
- 球员画像雷达图、相似球员检索

**必须打上"演示性/参考性"标签、不作决策依据的部分(诚实话术)：**
- **潜力预测 / 未来评级**：研究表明这类模型 ROC-AUC 约 0.69，受幸存者偏差、生物成熟度混杂严重影响。Demo 里用**可解释评分 + SHAP 归因**呈现，并明确标注"辅助参考，最终由球探/教练决定"。青训场景还需成熟度(PHV)校正，demo 若无成熟度数据，不要给出跨年龄的潜力断言。

**一句话对甲方**："这套 demo 展示的是从视频到量化指标的**全自动链路**；评级/潜力是可解释的辅助建议，不替代人的判断。"

---

## 1. 整体架构

```
┌─────────────┐   ┌──────────────────────────────┐   ┌────────────────┐   ┌──────────────┐
│ 视频输入     │──▶│  离线 CV 管道 (batch)          │──▶│ 分析/建模层     │──▶│ 展示层 (Web)  │
│ .mp4 单机位  │   │  检测→追踪→分队→号码→校准→球     │   │ 特征→指标→评分  │   │ 看板+标注视频 │
└─────────────┘   └──────────────────────────────┘   └────────────────┘   └──────────────┘
                            │ 产出                          │ 产出
                            ▼                               ▼
                     tracks.parquet                   players.json / events.json
                     minimap coords                   (前端唯一数据源)
```

**关键设计：CV 管道离线跑一次，产出结构化文件(parquet/JSON)；前端与后端解耦，只读 JSON。** 这样 demo 演示时无需实时推理，稳定、可复现、可反复播放。

---

## 2. 技术栈选型(全部开源、成熟、可快速落地)

| 层 | 选型 | 说明 |
|---|---|---|
| 语言/框架 | Python 3.10+, PyTorch | 生态最全 |
| 检测 | **Ultralytics YOLO**(v8/v11) | 现成预训练 + 易微调；球员/球检测 |
| 追踪 (MOT) | **ByteTrack**(经 `supervision` 封装) | 无需训练，直接用 |
| CV 工具库 | **Roboflow `supervision`** | 检测/追踪/标注/热区/线数一体，大幅省代码 |
| 分队 | SigLIP/ResNet embedding + UMAP + KMeans，或颜色直方图聚类 | Roboflow sports 有现成方案 |
| 场地校准 | 足球场关键点检测模型 + `cv2.findHomography` | Roboflow `sports` 提供 pitch keypoint 模型 |
| 球衣号码 | 号码区域裁剪 + OCR(PaddleOCR)或小分类头 | demo 可选，锦上添花 |
| 姿态(可选) | MMPose / RTMPose | 二期再加，做技术动作 |
| 表现量化 | **`socceraction`**(VAEP/xT) | 需事件数据；或从追踪近似 |
| 建模 | scikit-learn / XGBoost / SHAP | 评分 + 可解释归因 |
| 足球可视化 | **`mplsoccer`** | 热区图、球场图、pass map |
| 后端 API | **FastAPI** | 轻量，读 JSON 出接口 |
| 前端 | **Streamlit(MVP 首选)** → 后续可迁 React | Streamlit 一天出看板；要更精美再上 React+Plotly |
| 数据格式 | parquet(轨迹) + JSON(球员/事件) | |

> **强烈建议起点**：直接 clone `roboflow/sports` 仓库(含足球检测、分队、pitch keypoints、radar view 完整示例)，在其基础上改，可省去 60%+ 的 CV 代码量。若甲方能接受采购，SkillCorner Data On Demand 可直接产出 XY 追踪(约 5 小时/场，CSV)，跳过整个 CV 管道。

---

## 3. 模块拆解(每个模块：输入→输出→选型→难点)

### M1. 视频预处理
- **输入**：原始 `.mp4`(单机位/广播机位)
- **输出**：标准化帧(固定 fps，如 25；分辨率归一)
- **实现**：`ffmpeg` 抽帧/转码；记录 fps 用于后续速度换算

### M2. 球员/球检测
- **输出**：每帧 bbox + 类别(player/goalkeeper/referee/ball)
- **选型**：YOLO 预训练 → 用少量本场景数据微调更稳；球是小目标，单独调阈值
- **难点**：球被遮挡/高速运动漏检 → 用追踪补插值

### M3. 多目标追踪(MOT)
- **输出**：每个 bbox 带持久 `track_id`
- **选型**：ByteTrack(`supervision.ByteTrack`)
- **难点**：球员外观相似、遮挡后 ID 切换 → demo 可接受少量 ID switch；必要时加 ReID(OSNet/FastReID)后处理做 track 合并

### M4. 队伍归属(team assignment)
- **输出**：每个 track_id → team A / team B / GK / referee
- **选型**：裁剪球员图块 → 提 embedding(SigLIP)→ UMAP 降维 → KMeans 聚 2 类；或球衣主色聚类
- **难点**：守门员/裁判单独处理；光照不均 → 用整场统计投票稳定归属

### M5. 场地校准与小地图(pitch registration → minimap)
- **输出**：每帧球员的**球场真实坐标**(米)，用于小地图与距离计算
- **选型**：pitch keypoint 检测模型 → 与标准球场模板求 homography(`cv2.findHomography`)→ 逐帧 warp
- **难点**：单机位视角、边线出画 → 关键点少时用时间平滑；这是 demo"高级感"的关键，值得投入

### M6. 球衣号码识别(可选，加分项)
- **输出**：track_id → 号码 → 关联真实球员姓名(需名单)
- **选型**：号码区域 crop + PaddleOCR / 小分类模型

### M7. 事件/动作近似(demo 简化版)
- **输出**：传球、控球、射门等事件(带时间戳、位置)
- **选型**：基于球-球员距离规则近似(参考 SkillCorner：距离 <3.5m 且时间对齐判定持球)；或接入 SoccerNet action spotting 预训练模型
- **难点**：全自动 recall 不足 → demo 里对关键事件保留"人工校验"入口

---

## 4. 分析/建模层

### 4.1 体能指标(可靠、直接展示)
从 M5 的真实坐标计算：
- 跑动总距离、分速度区间距离(walk/jog/run/sprint)
- 最高速度、加速度、冲刺次数(阈值可配)
- 热区图(mplsoccer 二维直方图)、平均位置、活动范围

### 4.2 表现量化(持球价值)
- 有事件数据 → `socceraction` 跑 xT / VAEP，得每次动作的价值
- 仅追踪 → 用简化 xT(基于位置的威胁值网格)
- 输出：每名球员的贡献值、进攻/防守占比

### 4.3 球员画像与评分(演示性，须可解释)
- **画像雷达**：体能 / 位置感 / 持球贡献 / 活跃度 等维度(0–100 归一)
- **相似球员**：对指标向量做最近邻检索(demo 可用同场其他球员或内置样本库)
- **潜力/评级**：XGBoost 或**透明加权评分**产出总分 + **SHAP 归因图**(说明"为什么高/低")
- ⚠️ **务必**在 UI 上标注：*"评级为算法辅助参考，受样本与成熟度因素影响，不作选拔/去选拔的唯一依据。"* 若涉及未成年人，需父母同意、数据最小化(GDPR / 未成年人保护)。

---

## 5. 数据流与 JSON Schema(前端唯一数据源)

**`players.json`(示例)：**
```json
{
  "match_id": "demo_001",
  "video_meta": { "fps": 25, "duration_s": 300, "resolution": "1920x1080" },
  "players": [
    {
      "track_id": 7,
      "team": "A",
      "jersey_number": 10,
      "name": null,
      "physical": {
        "distance_m": 1123.4,
        "top_speed_kmh": 31.2,
        "sprints": 8,
        "avg_position": { "x": 62.1, "y": 34.0 }
      },
      "performance": { "xt_sum": 0.83, "actions": 42, "pass_pct": 0.86 },
      "profile": { "physical": 78, "positioning": 71, "on_ball": 65, "activity": 80 },
      "rating": {
        "score": 74,
        "explain": [
          { "feature": "sprint_distance", "shap": 0.12 },
          { "feature": "xt_sum", "shap": 0.08 }
        ],
        "disclaimer": "演示性评级，非决策依据"
      },
      "heatmap_ref": "heatmaps/track_7.png"
    }
  ]
}
```
**`tracks.parquet`**：逐帧 `frame, track_id, x_img, y_img, x_pitch, y_pitch, team`(供小地图回放)。

---

## 6. 展示层设计(甲方看到什么)

一个 Streamlit 看板，4 个页签：

1. **标注视频**：原视频叠加 bbox + track_id + 队伍色 + 号码(supervision 一行标注)。**最直观、最抓眼球**。
2. **战术小地图回放**：2D 俯视 minimap 随进度条同步播放，含跑位轨迹。
3. **球员卡片**：选择某球员 → 雷达图 + 热区图 + 体能指标 + xT 贡献。
4. **评级与归因**：总分排序 + SHAP 归因条形图 + 醒目免责声明。

> 演示脚本建议：先放标注视频("看，全自动识别每个人")→ 切小地图("变成教练视角的战术图")→ 点开某球员卡片("量化他的跑动与贡献")→ 最后评级页("算法给出辅助排序，但决策在人")。

---

## 7. 建议目录结构与实现顺序(给智能助手)

```
soccer-demo/
├── data/
│   ├── raw/                 # 输入视频
│   ├── frames/              # 抽帧
│   └── outputs/             # tracks.parquet, players.json, heatmaps/
├── src/
│   ├── m1_preprocess.py     # ffmpeg 转码抽帧
│   ├── m2_detect.py         # YOLO 检测
│   ├── m3_track.py          # ByteTrack (supervision)
│   ├── m4_team.py           # 分队聚类
│   ├── m5_pitch.py          # homography + 真实坐标
│   ├── m6_number.py         # (可选) 号码 OCR
│   ├── m7_events.py         # 事件近似
│   ├── features.py          # 体能/xT 特征
│   ├── model.py             # 评分 + SHAP
│   └── build_json.py        # 汇总产出 players.json
├── app/
│   └── dashboard.py         # Streamlit 看板
├── requirements.txt
└── README.md
```

**推荐实现顺序(每步都可单独验证，渐进出效果)：**
1. **M1→M2→M3** 跑通，导出**标注视频**——这一步就已经能给甲方看第一版 demo。
2. **M4 分队** → 标注视频带队伍色。
3. **M5 校准 + 小地图**——技术含量最高、最出彩，重点投入。
4. **features.py**：体能指标 + 热区图 → 球员卡片。
5. **M7 + socceraction**：持球价值(有事件数据才做，否则用简化 xT)。
6. **model.py**：评分 + SHAP(带免责声明)。
7. **dashboard.py**：Streamlit 串起全部，准备演示。

> **时间盒建议**：第 1–4 步是 demo 的"必须项"，优先保证；第 5–6 步是加分项，时间紧可先用占位/规则版，后补模型。

---

## 8. 关键依赖与启动

```bash
pip install ultralytics supervision mplsoccer socceraction \
            xgboost shap scikit-learn paddleocr \
            fastapi uvicorn streamlit plotly opencv-python pandas pyarrow
# 起点：直接参考 roboflow/sports 仓库的 soccer 示例
```

---

## 9. 风险与话术清单(演示前必读)

| 风险 | 应对 |
|---|---|
| ID switch / 漏检被甲方看到 | 选一段画质好、遮挡少的片段做主演示；标注视频接受少量瑕疵 |
| 小地图坐标漂移 | 关键点检测不稳时做时间平滑；演示用校准良好的片段 |
| 甲方追问"潜力预测准不准" | 诚实：辅助排序，ROC-AUC 量级有限，决策在人；青训需成熟度校正 |
| 未成年人数据 | 若真实青训数据，需父母同意、数据最小化、单独存储(GDPR/未成年人保护) |
| 实时性 | 明确 demo 为**离线批处理**；实时是后续工程，不在 demo 承诺内 |

---

## 10. 从 Demo 到生产的升级路径(顺带对甲方讲清)
- CV：微调本场景检测/校准模型；加 ReID 提升长时追踪；上姿态做技术动作
- 数据：接入官方事件数据(StatsBomb/Wyscout)提升 xT/VAEP 精度
- 建模：补成熟度(PHV)、心理测评做**真正的青训潜力模型**；前瞻性时间分割验证
- 工程：Streamlit → React；加 MLOps(DVC/MLflow)、模型监控、公平性(RAE/成熟度分层)审计
- 合规：DPIA、DPO、人机协同(human-in-the-loop)固化到工作流
