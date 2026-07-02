"""基于分区局部匹配的 homography 精修：把检测白线中心线对齐到标准球场标线模板。

白线检测保持不变。取白线**中心线**像素作为"不完整"点集，去"完整"的标准球场标线模板上匹配。
标准标线沿长边分三段——a) 球门端(底线→罚球弧)、b) 中段(中圈+中线)、c) 对称的另一球门端——
各段分别对白线中心线做局部最近邻 ICP（更贴合局部结构），再把三段对应汇集，用 RANSAC 反解出
**一个**统一 homography（"同属一个刚性球场"的相互约束把三段重组为标准球场标线）。
"""

from __future__ import annotations

import cv2
import numpy as np

from .pitch_lines import white_line_mask
from .pitch_template import dense_line_points

_TPL_PTS = dense_line_points()          # (M, 2) 标准标线密采样点（含中圈+罚球弧），pitch 米

# 沿长边把球场分三段（罚球弧顶 x≈±32m 处切分）：a=球门端(底线→罚球弧)、
# b=中段(中圈+中线)、c=对称另一球门端。分区局部匹配后再重组一个统一 homography。
_X_SPLIT = 32.0
_REGIONS = [
    _TPL_PTS[:, 0] < -_X_SPLIT,
    np.abs(_TPL_PTS[:, 0]) <= _X_SPLIT,
    _TPL_PTS[:, 0] > _X_SPLIT,
]
_HALF_L = float(np.abs(_TPL_PTS[:, 0]).max())   # 半场长 ~52.5m
_HALF_W = float(np.abs(_TPL_PTS[:, 1]).max())   # 半场宽 ~34m


def _drop_near_touchline(h_init: np.ndarray) -> np.ndarray:
    """返回排除"近端长边"（画面底部、广播中通常不可见）后的模板点布尔掩膜。

    近端边线常在画外，若保留会把检测点强行匹配到不存在的线上、拉偏整体。以初值 homography
    投影两条长边中点，取投影更靠画面下方(image y 更大)者为近端，剔除其边线点（保留球门线角点）。
    """
    keep = np.ones(len(_TPL_PTS), dtype=bool)
    try:
        g = np.linalg.inv(h_init)
    except np.linalg.LinAlgError:
        return keep
    ys = _project(g, np.array([[0.0, -_HALF_W], [0.0, _HALF_W]]))[:, 1]
    if not np.all(np.isfinite(ys)):
        return keep
    near_y = -_HALF_W if ys[0] > ys[1] else _HALF_W
    is_sideline = (np.abs(_TPL_PTS[:, 1] - near_y) < 3.0) & (np.abs(_TPL_PTS[:, 0]) < _HALF_L - 2.0)
    keep[is_sideline] = False
    return keep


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
    w = np.where(np.abs(q[:, 2:3]) < 1e-9, np.nan, q[:, 2:3])  # 避免除零（无穷远点）
    return q[:, :2] / w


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
               gate: float, tpl: np.ndarray) -> float:
    """检测点到模板投影点的最近距离中位数（只统计 gate 内的），px。"""
    tproj = _project(g, tpl)
    inb = (tproj[:, 0] >= 0) & (tproj[:, 0] < w) & (tproj[:, 1] >= 0) & (tproj[:, 1] < h)
    tproj = tproj[inb]
    if len(tproj) < 4 or len(det) == 0:
        return float("inf")
    d = np.sqrt(((det[:, None, :] - tproj[None, :, :]) ** 2).sum(-1)).min(1)
    near = d[d < gate]
    return float(np.median(near)) if near.size else float("inf")


def _local_icp(
    h_init: np.ndarray, det: np.ndarray, tpl_reg: np.ndarray, w: int, h: int,
    iters: int = 6, gate_start: float = 55.0, gate_end: float = 18.0,
    min_corr: int = 15,
) -> tuple[np.ndarray, np.ndarray] | None:
    """对单个分区模板点做局部 ICP，返回收敛时的对应 (src_img, dst_pitch) 或 None。

    只用该分区模板点做最近邻匹配 → 只有落在该分区附近的检测点参与 → 局部对齐更贴合。
    """
    if len(tpl_reg) < 4:
        return None
    h_cur = h_init
    best: tuple[np.ndarray, np.ndarray] | None = None
    for i in range(iters):
        gate = gate_start + (gate_end - gate_start) * i / max(iters - 1, 1)
        try:
            g = np.linalg.inv(h_cur)
        except np.linalg.LinAlgError:
            break
        tproj = _project(g, tpl_reg)
        inb = (tproj[:, 0] >= 0) & (tproj[:, 0] < w) & (tproj[:, 1] >= 0) & (tproj[:, 1] < h)
        if int(inb.sum()) < 4:
            break
        d2 = ((det[:, None, :] - tproj[None, inb, :]) ** 2).sum(-1)
        idx = d2.argmin(1)
        dmin = np.sqrt(d2[np.arange(len(det)), idx])
        keep = dmin < gate
        if int(keep.sum()) < min_corr:
            break
        src = det[keep].astype(np.float32)
        dst = tpl_reg[inb][idx[keep]].astype(np.float32)
        h_new, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if h_new is None or not np.all(np.isfinite(h_new)):
            break
        h_cur, best = h_new, (src, dst)
    return best


def refine_homography_icp(
    h_img2pitch: np.ndarray, bgr: np.ndarray, outer: int = 2,
    min_corr: int = 40, max_disp_px: float = 260.0,
) -> tuple[np.ndarray, float, bool]:
    """分区局部匹配 + 重组精修，返回 (image->pitch, 残差px, 是否接受)。

    把标准标线沿长边分三段（球门端 a / 中段 b / 对称球门端 c），各自对白线中心线做局部
    ICP 得到更贴合的局部对应；再把三段的对应汇集，用 RANSAC 反解出**一个**统一 homography
    （利用"同属一个刚性球场"的相互约束重组标准球场标线）。关键点 homography 仅作初值、不显示。
    接受门槛：残差较初值下降 >=10% 且位移有界，否则原样返回输入 H（保证不劣化）。
    """
    h, w = bgr.shape[:2]
    det = _detected_centerline(bgr)
    if len(det) < min_corr:
        return h_img2pitch, float("inf"), False

    active = _drop_near_touchline(h_img2pitch)   # 剔除近端(画面底部)长边
    tpl_active = _TPL_PTS[active]
    r0 = _median_nn(np.linalg.inv(h_img2pitch), det, w, h, 55.0, tpl_active)
    H = h_img2pitch
    for _ in range(outer):
        srcs, dsts = [], []
        for reg in _REGIONS:
            res = _local_icp(H, det, _TPL_PTS[reg & active], w, h)
            if res is not None:
                srcs.append(res[0])
                dsts.append(res[1])
        if not srcs:
            break
        src = np.concatenate(srcs)
        dst = np.concatenate(dsts)
        if len(src) < min_corr:
            break
        H_new, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H_new is None or not np.all(np.isfinite(H_new)):
            break
        H = H_new

    r = _median_nn(np.linalg.inv(H), det, w, h, 55.0, tpl_active)
    if not np.isfinite(r) or r > 0.9 * r0:
        return h_img2pitch, r0, False
    ref = np.array([[0, 0], [45, 0], [-45, 0], [0, 30], [0, -30]], float)
    try:
        d0 = _project(np.linalg.inv(h_img2pitch), ref)
        d1 = _project(np.linalg.inv(H), ref)
    except np.linalg.LinAlgError:
        return h_img2pitch, r0, False
    if float(np.median(np.hypot(*(d1 - d0).T))) > max_disp_px:
        return h_img2pitch, r0, False
    return H, r, True
