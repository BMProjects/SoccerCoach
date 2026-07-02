"""SoccerCoach: 足球球员分析 Demo 的核心库。

坐标系约定（贯穿全库）：
- 球场坐标原点在球场中心 (0, 0)，单位米。
- x 轴沿长边 [-length/2, +length/2]，y 轴沿短边 [-width/2, +width/2]。
- 图像坐标 (x_img, y_img) 单位像素，原点左上角。
- 速度内部以 m/s 计算，展示层转 km/h。

模块分层：
- contracts: Pydantic 数据契约（前端唯一数据源的 schema）。
- pitch / geometry / calibration: 球场几何与像素↔球场标定。
- metrics / scoring: 运动指标与分位置透明评分。
- pipeline.*: 离线 CV 批处理各模块 M1-M5 与产出汇总。
- synth: 合成轨迹生成（无需真实视频即可端到端验证）。
"""

__version__ = "0.1.0"
