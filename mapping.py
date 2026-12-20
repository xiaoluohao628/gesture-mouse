# -*- coding: utf-8 -*-
"""
mapping.py — 坐标映射
=====================

纯数学，不碰系统、不碰摄像头，方便单独调参和单测。

两种模式：

  相对（默认）  手的位移量 × 增益 → 光标位移。像笔记本触控板。
                好处是手不用伸到画面边角，任何分辨率都不用重调。

  绝对          指尖位置线性映射到屏幕坐标。指哪打哪，演示很直观，
                但手要伸到画面边缘，且抖动会被放大屏幕/画面 倍。

为什么相对模式下要「按速度改增益」：
  静止时手会抖 1~2px，如果增益恒定 4 倍，光标就一直在抖。
  速度低 → 增益压到 0.5，几乎不动；手一甩 → 增益拉到 6，
  一下就能横跨全屏。这就是触控板的加速曲线，也是唯一能同时
  兼顾「点得准」和「跑得快」的办法。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class CursorMapper:
    def __init__(self, cfg, screen_w: int, screen_h: int):
        self.cfg = cfg
        self.sw = int(screen_w)
        self.sh = int(screen_h)

        self.x = self.sw / 2.0
        self.y = self.sh / 2.0

        self.absolute = False
        self.locked = False          # 点击期间锁住光标
        self.last_gain = 0.0

        self._prev: Optional[np.ndarray] = None
        self._scroll_prev: Optional[np.ndarray] = None
        self._scroll_acc = 0.0
        self._v_ema = 0.0

    # ------------------------------------------------------------------
    def reset_anchor(self):
        """重新锚定。切模式、丢手恢复后必须调，否则会跳一下。"""
        self._prev = None
        self._scroll_prev = None
        self._v_ema = 0.0

    def set_lock(self, on: bool):
        """
        点击期间冻结光标。

        捏合这个动作本身会让手轻微位移，如果光标还在跟，按下那一刻的落点
        和你看中的位置能差出十几个像素，小按钮永远点不准。
        """
        if on == self.locked:
            return
        self.locked = on
        self._prev = None            # 锁前锁后都不累积位移
        self._v_ema = 0.0

    def pos(self) -> Tuple[int, int]:
        return int(round(self.x)), int(round(self.y))

    # ------------------------------------------------------------------
    def update(self, point: Optional[Tuple[float, float]], dt: float,
               frame_w: int, frame_h: int) -> Tuple[int, int]:
        """喂一帧控制点，返回光标像素坐标。"""
        if point is None:
            self._prev = None
            return self.pos()

        cur = np.asarray(point, np.float32)
        if self._prev is None:
            self._prev = cur
            return self.pos()

        delta = cur - self._prev
        self._prev = cur

        if self.locked:
            self.last_gain = 0.0
            return self.pos()

        if self.absolute:
            self._apply_absolute(cur, frame_w, frame_h)
        else:
            self._apply_relative(delta, dt)

        c = int(self.cfg.CURSOR_CLAMP)
        self.x = float(np.clip(self.x, c, max(c, self.sw - 1 - c)))
        self.y = float(np.clip(self.y, c, max(c, self.sh - 1 - c)))
        return self.pos()

    # ------------------------------------------------------------------
    def _apply_relative(self, delta: np.ndarray, dt: float):
        v_raw = float(np.linalg.norm(delta)) / max(dt, 1e-3)

        # 速度也做一次平滑再判断「算不算静止」。
        # 只看单帧的话，噪声偶尔跳一帧就能把光标推出去，60 帧下来会明显爬行；
        # 平滑之后单帧尖峰被摊平，静止就是真的不动。
        self._v_ema = 0.5 * self._v_ema + 0.5 * v_raw
        v = self._v_ema

        if v < self.cfg.V_FREEZE:
            self.last_gain = 0.0
            return

        s = min(1.0, v / self.cfg.V_REF)
        gain = self.cfg.GAIN_MIN + (self.cfg.GAIN_MAX - self.cfg.GAIN_MIN) * (s ** self.cfg.ACCEL_EXP)
        self.last_gain = gain

        # x/y 保持浮点，取整只在送出去的时候做，慢速微动能累积起来
        self.x += float(delta[0]) * gain
        self.y += float(delta[1]) * gain

    def _apply_absolute(self, cur: np.ndarray, frame_w: int, frame_h: int):
        m = self.cfg.ABS_MARGIN
        span = max(1e-6, 1.0 - 2.0 * m)

        fx = (cur[0] / max(1, frame_w) - m) / span
        fy = (cur[1] / max(1, frame_h) - m) / span
        self.last_gain = 1.0

        self.x = float(np.clip(fx, 0.0, 1.0)) * (self.sw - 1)
        self.y = float(np.clip(fy, 0.0, 1.0)) * (self.sh - 1)

    # ------------------------------------------------------------------
    def scroll(self, point: Optional[Tuple[float, float]]) -> int:
        """返回本帧要滚的格数。手往上移 = 内容往上滚。"""
        if point is None:
            self._scroll_prev = None
            self._scroll_acc = 0.0
            return 0

        cur = np.asarray(point, np.float32)
        if self._scroll_prev is None:
            self._scroll_prev = cur
            return 0

        dy = float(cur[1] - self._scroll_prev[1])
        self._scroll_prev = cur

        self._scroll_acc += -dy if not self.cfg.SCROLL_INVERT else dy

        step = max(1.0, self.cfg.SCROLL_STEP)
        out = 0
        while abs(self._scroll_acc) >= step:
            s = 1 if self._scroll_acc > 0 else -1
            self._scroll_acc -= s * step
            out += s
        return out
