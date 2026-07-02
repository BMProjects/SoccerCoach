"""基于**线对应**的 homography 精修：把标准球场标线对齐到检测白线。

点-ICP 在初值偏差约一个线间距时会把每个投影点吸附到相邻的错误白线（局部极小），
导致越修越偏。线对齐改为整条线↔整条线匹配：

  1. 在检测白线掩膜上 Hough 提取直线段，并在投影中圈附近拟合椭圆得圆心；
  2. 用当前 homography 把模板每条直线投影到图像，按"方向夹角 + 垂距"匹配到检测线段；
  3. 以**点在线约束**（模板线端点经 H 投影须落在匹配到的检测直线上）+ 中圈圆心
     点对应，做归一化 DLT 求解 pitch→image 单应，迭代若干次由粗到精。

整条线匹配对"snap 到相邻线"免疫，比逐点 ICP 稳健得多。
"""

from __future__ import annotations

import cv2
import numpy as np

from .pitch_lines import white_line_mask
from .pitch_template import CENTER_CIRCLE_RADIUS_M, EDGES, roboflow_template_fifa

_TPL = roboflow_template_fifa()
_TPL_LINES = [(_TPL[a], _TPL[b]) for a, b in EDGES]  # 直线段（pitch 米）


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    """二维叉积标量 a×b（numpy>=2 已移除该形式）。"""
    return float(a[0] * b[1] - a[1] * b[0])


def _proj(g: np.ndarray, p) -> np.ndarray:
    """pitch->image：齐次投影单点，返回 (2,) 图像坐标。"""
    q = g @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def _hartley(pts: np.ndarray) -> np.ndarray:
    """Hartley 归一化矩阵：均值置零、平均距离归一到 sqrt(2)，改善 DLT 条件数。"""
    c = pts.mean(0)
    d = float(np.sqrt(((pts - c) ** 2).sum(1)).mean()) + 1e-9
    s = np.sqrt(2.0) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def _hough_segments(white: np.ndarray, min_len: float) -> list[tuple]:
    """在白线掩膜上提取直线段，返回 [((x1,y1),(x2,y2)), ...]。"""
    lines = cv2.HoughLinesP(white, 1, np.pi / 180, threshold=40,
                            minLineLength=int(min_len), maxLineGap=25)
    if lines is None:
        return []
    return [((float(x1), float(y1)), (float(x2), float(y2)))
            for x1, y1, x2, y2 in lines[:, 0]]


_CIRC_ANG = np.linspace(0, 2 * np.pi, 72, endpoint=False)
_CIRC_PTS = np.column_stack([CENTER_CIRCLE_RADIUS_M * np.cos(_CIRC_ANG),
                             CENTER_CIRCLE_RADIUS_M * np.sin(_CIRC_ANG)])


def _detect_center_circle(white: np.ndarray, segs: list[tuple],
                          g: np.ndarray) -> np.ndarray | None:
    """检测中圈圆心 (2,) 图像坐标：先擦除直线段（去半场线/边线污染），再窗口内拟合椭圆。

    只校验"近圆形"（长短轴比 <2.2）与"圆心靠近初值投影"，**不校验尺寸**——关键点
    homography 的误差可能正是尺度（中圈半径投偏），故尺寸不可信；圆心+多点 ICP 反过来
    纠正尺度。擦除直线后，中圈是窗口内主导曲线，拟合稳健。失败/被污染返回 None。
    """
    c0 = _proj(g, (0.0, 0.0))
    r0 = float(np.linalg.norm(_proj(g, (CENTER_CIRCLE_RADIUS_M, 0.0)) - c0))
    if not np.isfinite(r0) or r0 < 8:
        return None
    lines_mask = np.zeros_like(white)
    for (x1, y1), (x2, y2) in segs:
        cv2.line(lines_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 9)
    curves = cv2.bitwise_and(white, cv2.bitwise_not(lines_mask))
    ys, xs = np.where(curves > 0)
    if ys.size == 0:
        return None
    sel = np.hypot(xs - c0[0], ys - c0[1]) < 1.8 * r0
    if int(sel.sum()) < 25:
        return None
    pts = np.column_stack([xs[sel], ys[sel]]).astype(np.float32)
    try:
        (cx, cy), (ax1, ax2), _ = cv2.fitEllipse(pts)
    except cv2.error:
        return None
    lo, hi = min(ax1, ax2), max(ax1, ax2)
    if lo < 1e-3 or hi / lo > 2.2:                 # 非近圆 → 被直线残留污染，弃用
        return None
    if np.hypot(cx - c0[0], cy - c0[1]) > 1.5 * r0:
        return None
    return np.array([cx, cy])


def _circle_corr(g: np.ndarray, dt: np.ndarray, gx: np.ndarray, gy: np.ndarray,
                 search_px: float) -> list[tuple]:
    """中圈点级 ICP 对应：模板中圈点经 g 投影→距离变换梯度吸附到最近白线。

    中圈是场中唯一的孤立闭合曲线，对其做点 ICP 不会像平行直线那样"吸附到相邻线"，
    故可安全作强约束。返回 [(P_pitch, q_img), ...]。
    """
    h, w = dt.shape
    out = []
    for p in _CIRC_PTS:
        q = _proj(g, p)
        x, y = int(round(q[0])), int(round(q[1]))
        if not (0 <= x < w and 0 <= y < h):
            continue
        d = float(dt[y, x])
        if d >= search_px:
            continue
        gxv, gyv = float(gx[y, x]), float(gy[y, x])
        gn = float(np.hypot(gxv, gyv)) + 1e-6
        out.append((p, np.array([q[0] - d * gxv / gn, q[1] - d * gyv / gn])))
    return out


def _match(g: np.ndarray, segs: list[tuple], angle_tol: float,
           dist_tol: float) -> list[tuple]:
    """把模板直线（投影到图像后）匹配到检测线段，返回 [(A, B, seg), ...]（A,B 为 pitch 端点）。"""
    dirs = []
    for s in segs:
        v = np.array(s[1]) - np.array(s[0])
        nv = float(np.linalg.norm(v))
        if nv > 1e-3:
            dirs.append((v / nv, (np.array(s[0]) + np.array(s[1])) / 2, s))
    corrs = []
    for a_pt, b_pt in _TPL_LINES:
        a, b = _proj(g, a_pt), _proj(g, b_pt)
        v = b - a
        nv = float(np.linalg.norm(v))
        if nv < 1e-3 or not np.all(np.isfinite(v)):
            continue
        v = v / nv
        best, best_d = None, dist_tol
        for u, mid, s in dirs:
            ang = np.degrees(np.arccos(min(1.0, abs(float(u @ v)))))
            if ang > angle_tol:
                continue
            perp = abs(_cross2(v, mid - a))  # 检测段中点到模板投影线的垂距
            if perp < best_d:
                best, best_d = s, perp
        if best is not None:
            corrs.append((a_pt, b_pt, best))
    return corrs


def _solve(line_corrs: list[tuple], pt_corrs: list[tuple]) -> np.ndarray | None:
    """由线对应 + 点对应，归一化 DLT 求 pitch->image 单应 (3,3)。"""
    img_pts: list = []
    pit_pts: list = []
    for a, b, s in line_corrs:
        img_pts += [s[0], s[1]]
        pit_pts += [a, b]
    for p, q in pt_corrs:
        img_pts.append(q)
        pit_pts.append(p)
    if len(img_pts) < 4:
        return None
    ti = _hartley(np.array(img_pts, float))
    tp = _hartley(np.array(pit_pts, float))

    def hp(t, p):
        q = t @ np.array([p[0], p[1], 1.0])
        return q / q[2]

    rows = []
    for a, b, s in line_corrs:
        p1, p2 = hp(ti, s[0]), hp(ti, s[1])
        line = np.cross(p1, p2)                    # 归一化图像中的直线方程
        for p in (a, b):                           # 端点在线约束：line^T (g P) = 0
            pn = hp(tp, p)
            rows.append(np.concatenate([line[0] * pn, line[1] * pn, line[2] * pn]))
    for p, q in pt_corrs:                          # 点对应：g P ∝ q
        pn = hp(tp, p)
        cn = hp(ti, q)
        rows.append(np.concatenate([pn, np.zeros(3), -cn[0] * pn]))
        rows.append(np.concatenate([np.zeros(3), pn, -cn[1] * pn]))
    a_mat = np.asarray(rows)
    if a_mat.shape[0] < 8:
        return None
    _, _, vt = np.linalg.svd(a_mat)
    g_n = vt[-1].reshape(3, 3)
    try:
        g = np.linalg.inv(ti) @ g_n @ tp
    except np.linalg.LinAlgError:
        return None
    if abs(g[2, 2]) < 1e-12:
        return None
    return g / g[2, 2]


def _residual(g: np.ndarray, line_corrs: list[tuple],
              circ_center: np.ndarray | None) -> float:
    """对齐残差(px)：max(直线端点中位垂距, 中圈圆心偏移)——两者都需小才算对齐。"""
    ds = []
    for a_pt, b_pt, s in line_corrs:
        a, b = _proj(g, a_pt), _proj(g, b_pt)
        v = b - a
        nv = float(np.linalg.norm(v))
        if nv < 1e-3:
            continue
        v = v / nv
        for p in s:
            ds.append(abs(_cross2(v, np.array(p) - a)))
    line_med = float(np.median(ds)) if ds else 0.0
    circ_off = 0.0
    if circ_center is not None:
        circ_off = float(np.linalg.norm(_proj(g, (0.0, 0.0)) - circ_center))
    if not ds and circ_center is None:
        return float("inf")
    return max(line_med, circ_off)


def refine_homography_lines(
    h_img2pitch: np.ndarray, bgr: np.ndarray, iters: int = 6,
    angle_tol: float = 12.0, dist_tol: float = 45.0, min_lines: int = 2,
    min_len: float = 60.0, search_px: float = 40.0, max_disp_px: float = 200.0,
) -> tuple[np.ndarray, float, bool]:
    """线+中圈对齐精修，返回 (image->pitch, 残差px, 是否接受)。

    直线用线对应约束（免疫"吸附到相邻平行线"）；中圈先用连通域质心做粗跳变、再点级 ICP
    精修（中圈孤立，ICP 安全）。接受门槛：残差较初值下降 >=15% 且参考点位移有界。
    未接受时原样返回输入 H。
    """
    try:
        g = np.linalg.inv(h_img2pitch)
    except np.linalg.LinAlgError:
        return h_img2pitch, float("inf"), False

    white = white_line_mask(bgr)
    segs = _hough_segments(white, min_len)
    dt = cv2.distanceTransform(255 - white, cv2.DIST_L2, 3)
    gy, gx = np.gradient(dt.astype(np.float32))

    circ0 = _detect_center_circle(white, segs, g)
    if len(segs) < min_lines and circ0 is None:
        return h_img2pitch, float("inf"), False

    # circ0 为初值下检测到的"真实"圆心，作为固定锚点贯穿始终 → 残差度量一致、拒绝而非恶化
    r0 = _residual(g, _match(g, segs, angle_tol, dist_tol), circ0)
    g_cur, g_best, r_best = g, g, r0
    for _ in range(iters):
        line_corrs = _match(g_cur, segs, angle_tol, dist_tol)
        pt_corrs = _circle_corr(g_cur, dt, gx, gy, search_px)
        if circ0 is not None:
            pt_corrs = pt_corrs + [((0.0, 0.0), circ0)] * 3    # 固定圆心加权粗跳变
        # 约束不足（线太少且无中圈，或方向单一无中圈）→ 欠定，放弃
        if len(line_corrs) < min_lines and circ0 is None:
            break
        if circ0 is None:
            bins = {int(np.degrees(np.arctan2(*(_proj(g_cur, b) - _proj(g_cur, a))[::-1]))
                        % 180) // 25 for a, b, _s in line_corrs}
            if len(bins) < 2:
                break
        g_new = _solve(line_corrs, pt_corrs)
        if g_new is None or not np.all(np.isfinite(g_new)):
            break
        g_cur = g_new
        r = _residual(g_cur, _match(g_cur, segs, angle_tol, dist_tol), circ0)
        if r < r_best:
            g_best, r_best = g_cur, r

    if not np.isfinite(r_best) or r_best > 0.85 * r0:
        return h_img2pitch, r0, False
    ref = np.array([[0, 0], [45, 0], [-45, 0], [0, 30], [0, -30]], float)
    d0 = np.array([_proj(g, p) for p in ref])
    d1 = np.array([_proj(g_best, p) for p in ref])
    if float(np.median(np.hypot(*(d1 - d0).T))) > max_disp_px:
        return h_img2pitch, r0, False
    try:
        return np.linalg.inv(g_best), r_best, True
    except np.linalg.LinAlgError:
        return h_img2pitch, r0, False
