"""离线 CV 批处理管道各模块 M1-M5 与产出汇总。

重型 CV 依赖（torch/ultralytics/supervision）仅在对应模块内部导入，
核心几何/指标/契约/合成数据不依赖它们。
"""
