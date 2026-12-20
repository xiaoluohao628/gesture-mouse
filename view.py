# -*- coding: utf-8 -*-
"""
view.py — 界面
==============

一块 960x540 的逻辑画布：左边摄像头画面，右边状态面板，底部一行提示。

所有坐标都乘一个 UI 缩放系数。高 DPI 屏（200% 缩放）上如果按物理像素
直接画，窗口只有实际一半大，字也糊成一团；这里按缩放系数重画一遍，
字是原生分辨率渲染的，不会糊。

右边那块「屏幕缩略图」是最重要的调试工具：真实屏幕按比例缩成小矩形，
光标落点实时画在上面。不用来回切窗口看光标飘到哪，一眼就能判断映射对不对。

中文字用 Pillow 渲染再贴回画面（cv2.putText 不支持中文）。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gesture import MODE_FREEZE, MODE_IDLE, MODE_LOCK, MODE_MOVE, MODE_PAUSE, MODE_SCROLL
from track import HAND_EDGES, INDEX_TIP, MIDDLE_TIP, THUMB_TIP


class Text:
    def __init__(self, path: str):
        self.path = path
        self._fonts: Dict[int, ImageFont.FreeTypeFont] = {}
        self._cache: Dict[Tuple[str, int, tuple], np.ndarray] = {}

    def _font(self, size: int):
        f = self._fonts.get(size)
        if f is None:
            try:
                f = ImageFont.truetype(self.path, size)
            except Exception:
                try:
                    f = ImageFont.load_default(size)
                except Exception:
                    f = ImageFont.load_default()
            self._fonts[size] = f
        return f

    def _mask(self, s: str, size: int, color: tuple) -> np.ndarray:
        key = (s, size, tuple(color))
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        font = self._font(size)
        try:
            box = font.getbbox(s)
        except Exception:
            box = (0, 0, size * len(s), size)
        w = max(1, box[2] - box[0] + 4)
        h = max(1, box[3] - box[1] + 4)

        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(canvas).text(
            (2 - box[0], 2 - box[1]), s, font=font, fill=tuple(color) + (255,)
        )
        arr = np.array(canvas, dtype=np.uint8)

        if len(self._cache) > 500:
            self._cache.clear()
        self._cache[key] = arr
        return arr

    def draw(self, img, s, org, size=15, color=(238, 242, 248), anchor="lt"):
        if not s:
            return
        arr = self._mask(s, max(8, int(size)), color)
        h, w = arr.shape[:2]
        x, y = int(org[0]), int(org[1])
        if anchor[0] == "m":
            x -= w // 2
        elif anchor[0] == "r":
            x -= w
        if anchor[1] == "m":
            y -= h // 2
        elif anchor[1] == "b":
            y -= h
        _blend(img, arr, x, y)

    def size(self, s: str, size: int, color=(238, 242, 248)):
        arr = self._mask(s, max(8, int(size)), color)
        return arr.shape[1], arr.shape[0]


def _blend(dst: np.ndarray, src: np.ndarray, x: int, y: int):
    h, w = src.shape[:2]
    H, W = dst.shape[:2]

    x0 = max(0, -x)
    y0 = max(0, -y)
    x1 = min(w, W - x)
    y1 = min(h, H - y)
    if x1 <= x0 or y1 <= y0:
        return

    sub = src[y0:y1, x0:x1]
    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
    roi = dst[y + y0 : y + y1, x + x0 : x + x1]
    roi[:] = (
        sub[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)


MODE_COLOR = {
    MODE_MOVE: "accent",
    MODE_SCROLL: "ok",
    MODE_PAUSE: "warn",
    MODE_FREEZE: "warn",
    MODE_LOCK: "warn",
    MODE_IDLE: "muted",
}


class View:
    def __init__(self, cfg, screen_w: int, screen_h: int, scale: float = 1.0):
        self.cfg = cfg
        self.s = max(0.8, float(scale))
        self.sw = int(screen_w)
        self.sh = int(screen_h)
        self.text = Text(cfg.FONT)

        self.W = self.px(cfg.VIEW_W)
        self.H = self.px(cfg.VIEW_H)
        self.canvas = np.zeros((self.H, self.W, 3), np.uint8)

        self.cam_w = self.px(640)
        self.cam_h = self.px(480)
        self.panel_x = self.px(640)
        self.bar_y = self.px(480)

        self.thumb_w = self.px(280)
        self.thumb_h = max(self.px(60), int(round(self.thumb_w * self.sh / max(1, self.sw))))
        self.thumb_x = self.px(660)
        self.thumb_y = self.px(48)

        self._pts: Optional[np.ndarray] = None
        self._pts_sx = 1.0
        self._pts_sy = 1.0

    def px(self, v: float) -> int:
        return int(round(v * self.s))

    def set_points(self, pts: Optional[np.ndarray]):
        """平滑后的关键点由外部塞进来，视图层不持有追踪状态。"""
        self._pts = pts

    # ------------------------------------------------------------------
    def _c(self, name: str) -> tuple:
        cfg = self.cfg
        return {
            "accent": cfg.C_ACCENT,
            "ok": cfg.C_OK,
            "warn": cfg.C_WARN,
            "muted": cfg.C_MUTED,
            "danger": cfg.C_DANGER,
            "text": cfg.C_TEXT,
        }[name]

    # ------------------------------------------------------------------
    def compose(self, frame_rgb: np.ndarray, st, mapper, real: bool, fps: float,
                gesture_ok: bool = True) -> np.ndarray:
        cfg = self.cfg
        img = self.canvas
        img[:] = cfg.C_BG

        # ---------------- 左侧：摄像头 ----------------
        fh, fw = frame_rgb.shape[:2]
        if (fw, fh) != (self.cam_w, self.cam_h):
            frame_rgb = cv2.resize(
                frame_rgb, (self.cam_w, self.cam_h), interpolation=cv2.INTER_LINEAR
            )
        img[0 : self.cam_h, 0 : self.cam_w] = frame_rgb

        self._pts_sx = self.cam_w / max(1, fw)
        self._pts_sy = self.cam_h / max(1, fh)
        if st.hand_found and st.palm is not None and self._pts is not None:
            self._skeleton(img, st)

        # ---------------- 右侧：面板 ----------------
        img[0 : self.bar_y, self.panel_x : self.W] = cfg.C_PANEL
        cv2.line(img, (self.panel_x, 0), (self.panel_x, self.bar_y), cfg.C_LINE, 1)

        self._screen_thumb(img, mapper, st)
        self._status_block(img, st, gesture_ok)

        self.text.draw(
            img,
            f"{fps:.0f} fps",
            (self.thumb_x + self.thumb_w, self.thumb_y - self.px(12)),
            self.px(11),
            cfg.C_MUTED,
            "rt",
        )

        # ---------------- 底部 ----------------
        img[self.bar_y : self.H, :] = cfg.C_PANEL
        cv2.line(img, (0, self.bar_y), (self.W, self.bar_y), cfg.C_LINE, 1)
        self._bottom(img, real)

        return img

    # ------------------------------------------------------------------
    def _skeleton(self, img, st):
        """画 21 点骨架。刻意画细、画淡，别盖住手本身。"""
        cfg = self.cfg
        raw = self._pts
        if raw is None:
            return

        pts = np.column_stack((raw[:, 0] * self._pts_sx, raw[:, 1] * self._pts_sy))
        color = cfg.C_HAND
        w = max(1, self.px(1))

        for a, b in HAND_EDGES:
            cv2.line(
                img,
                (int(pts[a][0]), int(pts[a][1])),
                (int(pts[b][0]), int(pts[b][1])),
                tuple(int(c * 0.55) for c in color),
                w,
                cv2.LINE_AA,
            )
        for p in pts:
            cv2.circle(img, (int(p[0]), int(p[1])), self.px(2), color, -1, cv2.LINE_AA)

        # 拇指↔食指、拇指↔中指：这两条线就是点击判据，画出来方便调阈值
        for tip, on in ((INDEX_TIP, st.left_down), (MIDDLE_TIP, st.right_down)):
            col = cfg.C_OK if on else tuple(int(c * 0.75) for c in color)
            cv2.line(
                img,
                (int(pts[THUMB_TIP][0]), int(pts[THUMB_TIP][1])),
                (int(pts[tip][0]), int(pts[tip][1])),
                col,
                max(1, self.px(3)) if on else w,
                cv2.LINE_AA,
            )

        # 控制点：移动时标食指尖
        if st.point is not None:
            px, py = int(st.point[0] * self._pts_sx), int(st.point[1] * self._pts_sy)
            cv2.circle(img, (px, py), self.px(13), cfg.C_ACCENT, w, cv2.LINE_AA)
            cv2.circle(img, (px, py), self.px(2), cfg.C_ACCENT, -1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def _screen_thumb(self, img, mapper, st):
        cfg = self.cfg
        tx, ty, tw, th = self.thumb_x, self.thumb_y, self.thumb_w, self.thumb_h

        self.text.draw(img, "屏幕映射", (tx, ty - self.px(12)), self.px(12), cfg.C_MUTED)

        cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), (26, 33, 44), -1)
        cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), cfg.C_LINE, 1, cv2.LINE_AA)

        cv2.line(img, (tx + tw // 2, ty), (tx + tw // 2, ty + th), (36, 45, 58), 1)
        cv2.line(img, (tx, ty + th // 2), (tx + tw, ty + th // 2), (36, 45, 58), 1)

        cx = tx + int(round(mapper.x / max(1, self.sw) * tw))
        cy = ty + int(round(mapper.y / max(1, self.sh) * th))
        cx = min(max(tx + 2, cx), tx + tw - 2)
        cy = min(max(ty + 2, cy), ty + th - 2)

        on = st.left_down or st.right_down
        col = cfg.C_DANGER if on else cfg.C_ACCENT
        cv2.circle(img, (cx, cy), self.px(5), col, 1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), self.px(2), col, -1, cv2.LINE_AA)
        if on:
            cv2.circle(img, (cx, cy), self.px(11), col, 1, cv2.LINE_AA)

        self.text.draw(
            img,
            f"{self.sw} x {self.sh}",
            (tx + tw, ty + th + self.px(10)),
            self.px(11),
            cfg.C_MUTED,
            "rt",
        )

    # ------------------------------------------------------------------
    def _status_block(self, img, st, gesture_ok: bool):
        cfg = self.cfg
        x = self.thumb_x
        y = self.thumb_y + self.thumb_h + self.px(46)

        mode_col = self._c(MODE_COLOR.get(st.mode, "muted"))
        if st.hand_found:
            mode_txt, col = st.mode_cn, mode_col
        else:
            mode_txt = "等待手部" if gesture_ok else "手势不可用"
            col = cfg.C_MUTED
        self.text.draw(img, mode_txt, (x, y), self.px(22), col)

        y += self.px(36)
        for i, up in enumerate(st.fingers):
            cx = x + self.px(11) + i * self.px(26)
            fill = cfg.C_TEXT if up else (52, 60, 72)
            cv2.circle(
                img, (cx, y), self.px(6), fill,
                -1 if up else max(1, self.px(1)), cv2.LINE_AA,
            )

        y += self.px(30)
        self.text.draw(img, "拇指─食指", (x, y), self.px(12), cfg.C_MUTED)
        self._pinch_bar(img, x + self.px(92), y - self.px(5), self.px(168),
                        st.pinch_index, st.left_down)

        y += self.px(26)
        self.text.draw(img, "拇指─中指", (x, y), self.px(12), cfg.C_MUTED)
        self._pinch_bar(img, x + self.px(92), y - self.px(5), self.px(168),
                        st.pinch_middle, st.right_down)

        y += self.px(30)
        if st.left_down:
            self.text.draw(img, "左键按住（拖拽中）", (x, y), self.px(13), cfg.C_DANGER)
        elif st.right_down:
            self.text.draw(img, "右键按住", (x, y), self.px(13), cfg.C_DANGER)
        elif st.pre_lock:
            self.text.draw(img, "瞄准锁定 · 光标已冻住", (x, y), self.px(13), cfg.C_ACCENT)
        elif st.mode == MODE_LOCK:
            self.text.draw(img, "手可以放下，收回小指继续", (x, y), self.px(13), cfg.C_WARN)

    def _pinch_bar(self, img, x, y, w, ratio, down):
        """捏合距离画成进度条。白实线=按下阈值，灰虚线=预锁阈值。"""
        cfg = self.cfg
        h = max(3, self.px(6))
        cv2.rectangle(img, (x, y), (x + w, y + h), (34, 42, 54), -1)

        span = 0.90
        frac = min(1.0, max(0.0, 1.0 - ratio / span))
        thr = cfg.PINCH_ON
        col = cfg.C_DANGER if down else (cfg.C_OK if ratio < thr else cfg.C_MUTED)
        if frac > 0.01:
            cv2.rectangle(img, (x, y), (x + int(w * frac), y + h), col, -1)

        # 预锁阈值：越过这条橙色虚线，光标就提前冻住了
        pre = getattr(cfg, "PINCH_PRE", thr)
        pre_x = x + int(w * (1.0 - pre / span))
        step = max(3, self.px(4))
        for yy in range(y - self.px(4), y + h + self.px(4), step * 2):
            cv2.line(img, (pre_x, yy), (pre_x, min(yy + step, y + h + self.px(4))),
                     cfg.C_WARN, max(1, self.px(1)))

        tick = x + int(w * (1.0 - thr / span))
        cv2.line(img, (tick, y - self.px(3)), (tick, y + h + self.px(3)), (200, 210, 225), 1)

        self.text.draw(img, f"{ratio:.2f}", (x + w + self.px(6), y - self.px(1)),
                       self.px(11), cfg.C_MUTED)

    # ------------------------------------------------------------------
    def _bottom(self, img, real: bool):
        cfg = self.cfg
        y = self.px(510)

        if real:
            badge, col = "实控中", cfg.C_OK
        else:
            badge, col = "影子模式 · 不会动你的鼠标", cfg.C_WARN

        cv2.circle(img, (self.px(24), y), self.px(4), col, -1, cv2.LINE_AA)
        self.text.draw(img, badge, (self.px(38), y), self.px(14), col, "lm")

        self.text.draw(
            img,
            "F8 切换实控　·　F9 绝对/相对定位　·　ESC 急停退出",
            (self.W - self.px(24), y),
            self.px(13),
            cfg.C_MUTED,
            "rm",
        )
