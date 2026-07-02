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
    """绿茵场区域掩膜（HSV 绿色阈值 + 闭运算填洞），返回 uint8 二值(0/255)。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 30, 30), (95, 255, 255))
    return cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))


def field_boundary(green: np.ndarray) -> np.ndarray | None:
    """绿茵场最大连通轮廓（球场边界）；无有效区域返回 None。"""
    cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return c if cv2.contourArea(c) > 0.03 * green.size else None


def white_line_mask(bgr: np.ndarray) -> np.ndarray:
    """在绿色球场区域内提取白线像素（只保留细长线状结构），返回 uint8 二值(0/255)。

    关键：剔除白球衣/广告牌等紧凑白色块（会把 homography 拉偏）——只保留"细"或"长条"
    的连通域。绿色场地掩膜把场外白色排除，连通域形状过滤把场内白衣排除。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = green_field_mask(bgr)
    field = cv2.erode(green, np.ones((5, 5), np.uint8))  # 收一点，避开边界杂白
    white = cv2.inRange(hsv, (0, 0, 165), (180, 60, 255))
    lines = cv2.morphologyEx(cv2.bitwise_and(white, field), cv2.MORPH_OPEN,
                             np.ones((2, 2), np.uint8))

    # 连通域形状过滤：保留细(短边<=8px)或强长条(长宽比>=5)，剔除紧凑白块（球衣等）
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    good = np.zeros(n, dtype=bool)
    for i in range(1, n):
        w, h, area = int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        short, long_ = min(w, h), max(w, h)
        good[i] = area >= 12 and (short <= 8 or long_ / max(short, 1) >= 5)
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
