"""基于 ICP 的 homography 精修：把检测白线中心线对齐到标准球场标线模板。

白线检测保持不变。取白线**中心线**像素作为"不完整"点集（现场只看得到部分标线），
去"完整"的标准球场标线模板点集上做最近邻匹配：每个检测点找模板（经当前 homography 投影
到图像后）的最近点，建立对应，用 RANSAC 求使**总距离最小**的 homography，迭代并逐步收紧
邻域阈值以剔除球衣/广告/未建模弧段等离群点。
"""

from __future__ import annotations

import cv2
import numpy as np

from .pitch_lines import white_line_mask
from .pitch_template import dense_line_points

_TPL_PTS = dense_line_points()          # (M, 2) 标准标线密采样点（含中圈+罚球弧），pitch 米


def _skeleton(mask: np.ndarray) -> np.ndarray:
    """形态学骨架（细化到中心线），返回 uint8 二值(0/255)。"""
    skel = np.zeros_like(mask)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    img = mask.copy()
    while cv2.countNonZero(img) > 0:
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, elem)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, opened))
        img = cv2.erode(img, elem)
    return skel


def _project(g: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pitch->image：批量齐次投影 (N,2)->(N,2)。"""
    h = np.column_stack([pts, np.ones(len(pts))])
    q = h @ g.T
    return q[:, :2] / q[:, 2:3]


def _detected_centerline(bgr: np.ndarray, max_pts: int = 600) -> np.ndarray:
    """白线中心线像素坐标 (K,2) 图像 (x,y)；超量则随机下采样（固定种子）。"""
    skel = _skeleton(white_line_mask(bgr))
    ys, xs = np.where(skel > 0)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    if len(pts) > max_pts:
        idx = np.random.default_rng(0).choice(len(pts), max_pts, replace=False)
        pts = pts[idx]
    return pts


def _median_nn(g: np.ndarray, det: np.ndarray, w: int, h: int,
               gate: float) -> float:
    """检测点到模板投影点的最近距离中位数（只统计 gate 内的），px。"""
    tproj = _project(g, _TPL_PTS)
    inb = (tproj[:, 0] >= 0) & (tproj[:, 0] < w) & (tproj[:, 1] >= 0) & (tproj[:, 1] < h)
    tproj = tproj[inb]
    if len(tproj) < 4 or len(det) == 0:
        return float("inf")
    d = np.sqrt(((det[:, None, :] - tproj[None, :, :]) ** 2).sum(-1)).min(1)
    near = d[d < gate]
    return float(np.median(near)) if near.size else float("inf")


def refine_homography_icp(
    h_img2pitch: np.ndarray, bgr: np.ndarray, iters: int = 8,
    gate_start: float = 55.0, gate_end: float = 20.0, min_corr: int = 40,
    max_disp_px: float = 260.0,
) -> tuple[np.ndarray, float, bool]:
    """ICP 精修，返回 (image->pitch, 残差px, 是否接受)。

    每次迭代：模板点经 g 投影到图像 → 每个检测中心线点取最近模板点 → 距离 < gate 的作为
    对应 → RANSAC 重估 image->pitch → 收紧 gate。接受门槛：残差较初值下降 >=10% 且位移有界，
    否则原样返回输入 H（保证不劣化）。
    """
    h, w = bgr.shape[:2]
    det = _detected_centerline(bgr)
    if len(det) < min_corr:
        return h_img2pitch, float("inf"), False
    tpl = _TPL_PTS

    r0 = _median_nn(np.linalg.inv(h_img2pitch), det, w, h, gate_start)
    H_cur, H_best, r_best = h_img2pitch, h_img2pitch, r0
    for i in range(iters):
        gate = gate_start + (gate_end - gate_start) * i / max(iters - 1, 1)
        try:
            g = np.linalg.inv(H_cur)
        except np.linalg.LinAlgError:
            break
        tproj = _project(g, tpl)
        inb = (tproj[:, 0] >= 0) & (tproj[:, 0] < w) & (tproj[:, 1] >= 0) & (tproj[:, 1] < h)
        if int(inb.sum()) < 4:
            break
        d2 = ((det[:, None, :] - tproj[None, inb, :]) ** 2).sum(-1)
        idx = d2.argmin(1)
        dmin = np.sqrt(d2[np.arange(len(det)), idx])
        keep = dmin < gate
        if int(keep.sum()) < min_corr:
            break
        src = det[keep].astype(np.float32)                 # 图像点（不完整集）
        dst = tpl[inb][idx[keep]].astype(np.float32)       # 对应模板点（完整集）pitch
        H_new, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H_new is None or not np.all(np.isfinite(H_new)):
            break
        H_cur = H_new
        r = _median_nn(np.linalg.inv(H_cur), det, w, h, gate_start)
        if r < r_best:
            H_best, r_best = H_cur, r

    if not np.isfinite(r_best) or r_best > 0.9 * r0:
        return h_img2pitch, r0, False
    ref = np.array([[0, 0], [45, 0], [-45, 0], [0, 30], [0, -30]], float)
    try:
        d0 = _project(np.linalg.inv(h_img2pitch), ref)
        d1 = _project(np.linalg.inv(H_best), ref)
    except np.linalg.LinAlgError:
        return h_img2pitch, r0, False
    if float(np.median(np.hypot(*(d1 - d0).T))) > max_disp_px:
        return h_img2pitch, r0, False
    return H_best, r_best, True
