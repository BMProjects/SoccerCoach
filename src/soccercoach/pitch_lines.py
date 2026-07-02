"""绿茵场白线检测 + 基于线对齐的 homography 精修。

思路：关键点模型给出近似 homography，但常与真实白线差 ~1m。真实白线是客观不变的基准，
故在绿色球场区域内提取白色长线像素，再用 ICP 把"模板球场线经 homography 投影到图像"
对齐到检测到的白线像素上，迭代精修 homography → 让识别的球场线贴合真实白线。
配合逐帧关键点初值 + 前后帧光流传递，兼顾相机连续性与球场几何不变性。
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import apply_homography


def green_field_mask(bgr: np.ndarray) -> np.ndarray:
    """绿茵场区域掩膜：先降采样+模糊识别大块绿地，取最大连通域并填充→平滑区域。

    降采样+模糊抑制噪声/小锯齿；开运算去观众席等零散绿点；只保留最大绿色连通域=球场，
    从而排除球场外的绿色（如绿衣观众）。返回全尺寸 uint8 二值(0/255)。
    """
    h, w = bgr.shape[:2]
    small = cv2.GaussianBlur(cv2.resize(bgr, (w // 4, h // 4)), (5, 5), 0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (30, 30, 30), (95, 255, 255))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(g)
    if cnts:
        cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def field_boundary(green: np.ndarray) -> np.ndarray | None:
    """球场边界：最大绿色轮廓做多边形拟合（贴合边缘、去锯齿），无有效区域返回 None。"""
    cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.03 * green.size:
        return None
    return cv2.approxPolyDP(c, 0.005 * cv2.arcLength(c, True), True)


def white_line_mask(bgr: np.ndarray) -> np.ndarray:
    """场内白色长线/曲线/闭合曲线掩膜（按球场尺度筛连通域），返回 uint8 二值(0/255)。

    白色 top-hat（相对对比，抗割草条纹）→ 闭运算连断裂 → **按球场尺度的连通性筛选**：
    只保留跨度达到球场相当比例、且"细长/低填充"（线、弧、中圈）的连通域，剔除球员（紧凑
    高填充块）与离散小聚集。
    """
    field = cv2.erode(green_field_mask(bgr), np.ones((7, 7), np.uint8))
    nf, lf, sf, _ = cv2.connectedComponentsWithStats(field, connectivity=8)
    if nf <= 1:
        return np.zeros(field.shape, np.uint8)
    fi = 1 + int(np.argmax(sf[1:, cv2.CC_STAT_AREA]))  # 最大绿色连通域=球场
    field = np.where(lf == fi, 255, 0).astype(np.uint8)  # 排除场外零散绿（观众等）
    fw, fh = int(sf[fi, cv2.CC_STAT_WIDTH]), int(sf[fi, cv2.CC_STAT_HEIGHT])
    span_min = 0.10 * max(fw, fh)   # 线跨度至少为球场长边的 ~10%

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    m = cv2.bitwise_and(cv2.inRange(tophat, 18, 255), field)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    good = np.zeros(n, dtype=bool)
    for i in range(1, n):
        ww, hh, area = int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        fill = area / max(ww * hh, 1)          # 填充率：线/弧低，球员块高
        elong = max(ww, hh) / max(min(ww, hh), 1)
        good[i] = (max(ww, hh) >= span_min and area >= 30
                   and (fill <= 0.35 or elong >= 4))
    return np.where(good[labels], 255, 0).astype(np.uint8)


def refine_homography(
    h_img2pitch: np.ndarray, bgr: np.ndarray, template_pts: np.ndarray,
    iters: int = 3, search_px: float = 25.0, min_pts: int = 25,
) -> tuple[np.ndarray, float]:
    """用白线把 homography 精修对齐，返回 (精修后的 image->pitch, 中位残差px)。

    对齐失败/点太少时返回原 H 与 inf。以"投影模板点→最近白线像素"为对应，
    用距离变换的梯度把投影点吸附到最近白线，RANSAC 重估 pitch->image，迭代若干次。
    """
    try:
        g = np.linalg.inv(h_img2pitch)  # pitch -> image
    except np.linalg.LinAlgError:
        return h_img2pitch, float("inf")

    mask = white_line_mask(bgr)
    if int(mask.sum()) < 255 * min_pts:  # 白线太少（远景/遮挡）
        return h_img2pitch, float("inf")
    dt = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    gy, gx = np.gradient(dt.astype(np.float32))
    h, w = mask.shape

    def residual(gmat) -> float:
        pr = apply_homography(gmat, template_pts)
        m = (pr[:, 0] >= 0) & (pr[:, 0] < w) & (pr[:, 1] >= 0) & (pr[:, 1] < h)
        if m.sum() < min_pts:
            return float("inf")
        d = dt[pr[m, 1].astype(np.int32), pr[m, 0].astype(np.int32)]
        return float(np.median(d))

    g0, resid0 = g, residual(g)
    ref = np.array([[0, 0], [50, 30], [-50, 30], [50, -30], [-50, -30]], float)  # 参考点(米)
    ref0 = apply_homography(g0, ref)

    best_g, best_resid = g, float("inf")
    for _ in range(iters):
        proj = apply_homography(g, template_pts)          # pitch -> image
        xi, yi = proj[:, 0], proj[:, 1]
        inb = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if int(inb.sum()) < min_pts:
            break
        ix = xi[inb].astype(np.int32)
        iy = yi[inb].astype(np.int32)
        d = dt[iy, ix]
        near = d < search_px
        if int(near.sum()) < min_pts:
            break
        d = d[near]
        px, py = xi[inb][near], yi[inb][near]
        gxv, gyv = gx[iy[near], ix[near]], gy[iy[near], ix[near]]
        gn = np.hypot(gxv, gyv) + 1e-6
        tgt = np.column_stack([px - d * gxv / gn, py - d * gyv / gn])  # 吸附到白线
        src = template_pts[inb][near]
        g_new, _ = cv2.findHomography(src, tgt, cv2.RANSAC, 3.0)
        if g_new is None:
            break
        g = g_new
        resid = float(np.median(d))
        if resid < best_resid:
            best_g, best_resid = g, resid

    # 接受门槛：必须比初值明显更贴合，且 homography 变化有界（防过拟合到白衣/广告牌）
    if not np.isfinite(best_resid) or best_resid > 0.9 * resid0:
        return h_img2pitch, resid0
    disp = float(np.median(np.hypot(*(apply_homography(best_g, ref) - ref0).T)))
    if disp > 80.0:  # 修正幅度过大 → 视为过拟合，拒绝
        return h_img2pitch, resid0
    try:
        return np.linalg.inv(best_g), best_resid
    except np.linalg.LinAlgError:
        return h_img2pitch, resid0
