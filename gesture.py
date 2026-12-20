# -*- coding: utf-8 -*-
"""
gesture.py — 手势状态机
=======================

输入：一帧的手部关键点。输出：鼠标听得懂的动作。

设计原则只有一条：**用「伸几根手指」切模式，用「捏合」产生点击。**

    只伸食指            → 移动光标
    食指 + 小指         → 暂停锁定（光标冻住，手可以随便收回、重新摆位）
    拇指捏食指          → 左键（捏住不放就是拖拽）
    拇指捏中指          → 右键
    食指 + 中指         → 滚轮
    握拳                → 抬起鼠标（光标冻结，可以重新摆位或放下手）
    张开五指            → 搁手（光标冻结）

「暂停」用食指 + 小指，而不是握拳，也不是拇指：收手的过程中手在画面里
是一段持续位移，握拳要先收起食指，收的过程光标就跟着跑了。翘小指时
食指和中指的位置一点不动，冻结发生在位移之前。不用拇指是因为它平时
就爱外张，判据再怎么调都容易误触。

挥手、手掌侧转一律不响应。只认白名单姿势，比再设一个「急停手势」
安全得多——慌乱中乱挥两下不会点出任何东西。

点击的准确度靠「预锁」保证：拇指刚往食指靠就把光标冻住，不等确认按下。
确认按下要 2 帧（66ms），加上手指位移，那点延迟足够让落点偏出上百像素。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from track import (
    INDEX_TIP,
    MIDDLE_TIP,
    THUMB_TIP,
    Hand,
    fingers_up,
    palm_length,
    tip_gap_ratio,
    EmaSmoother,
)

MODE_MOVE = "move"
MODE_SCROLL = "scroll"
MODE_PAUSE = "pause"
MODE_FREEZE = "freeze"
MODE_LOCK = "lock"
MODE_IDLE = "idle"

MODE_CN = {
    MODE_MOVE: "移动光标",
    MODE_SCROLL: "滚动",
    MODE_PAUSE: "搁手暂停",
    MODE_FREEZE: "握拳冻结",
    MODE_LOCK: "食指+小指 · 已锁定",
    MODE_IDLE: "待机",
}


@dataclass
class GestureState:
    """一帧的完整手势结论。"""
    hand_found: bool = False
    mode: str = MODE_IDLE
    mode_cn: str = "待机"
    fingers: List[bool] = field(default_factory=lambda: [False] * 5)

    point: Optional[Tuple[float, float]] = None    # 当前控制点（画面像素）
    palm: Optional[Tuple[float, float]] = None

    pinch_index: float = 9.9       # 拇指↔食指 归一化距离
    pinch_middle: float = 9.9      # 拇指↔中指 归一化距离
    palm_len: float = 1.0

    left_down: bool = False
    right_down: bool = False
    left_event: Optional[str] = None    # "down" / "up"，只在状态翻转那一帧出现
    right_event: Optional[str] = None

    pre_lock: bool = False         # 拇指正在靠近，提前冻结光标（还没算捏上）

    lost_ms: int = 0


class EdgeCounter:
    """
    把「想要的状态」过滤成「确认后的状态」，只有翻转时才产生事件。

    摄像头噪声会让捏合在阈值附近反复跳，直接映射就会连点。要求连续 N 帧
    意见一致才翻转，代价是 2 帧 ≈ 66ms 的延迟，点击感觉不出来。
    """

    def __init__(self, need: int):
        self.need = max(1, int(need))
        self.count = 0

    def reset(self):
        self.count = 0

    def update(self, want: bool, cur: bool) -> bool:
        if want == cur:
            self.count = 0
            return cur
        self.count += 1
        if self.count >= self.need:
            self.count = 0
            return want
        return cur


class GestureEngine:
    """手 → 动作。无状态输入输出，方便单测。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.smooth = EmaSmoother(cfg.SMOOTH_ALPHA)

        self.mode = MODE_IDLE
        self._mode_cand = MODE_IDLE
        self._mode_count = 0

        self._left_cnt = EdgeCounter(cfg.PINCH_CONFIRM)
        self._right_cnt = EdgeCounter(cfg.PINCH_CONFIRM)

        self._left_down = False
        self._right_down = False
        self._pre_until = 0.0          # 预锁保持到什么时候
        self._li_hist = deque(maxlen=3)
        self._lm_hist = deque(maxlen=3)
        self.lost_since: Optional[float] = None

        # 平滑后的 21 点，给界面画骨架用（视图层不自己持有追踪状态）
        self.last_points: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def reset(self):
        """外部强制清空（切模式、重连摄像头时用）。"""
        self.smooth.reset()
        self.mode = MODE_IDLE
        self._mode_cand = MODE_IDLE
        self._mode_count = 0
        self._left_cnt.reset()
        self._right_cnt.reset()
        self._left_down = False
        self._right_down = False
        self._pre_until = 0.0
        self._li_hist.clear()
        self._lm_hist.clear()
        self.lost_since = None

    # ------------------------------------------------------------------
    def update(self, hand: Optional[Hand], now: float) -> GestureState:
        st = GestureState()

        # ---------------- 丢手 ----------------
        if hand is None:
            self.last_points = None
            if self.lost_since is None:
                self.lost_since = now
            st.lost_ms = int((now - self.lost_since) * 1000)
            st.hand_found = False

            if st.lost_ms < self.cfg.LOST_RELEASE_MS:
                # 短暂丢手：维持原状态，光标不动，按键不松
                st.mode = self.mode
                st.mode_cn = MODE_CN.get(self.mode, "")
                st.left_down = self._left_down
                st.right_down = self._right_down
                return st

            # 丢手太久：松掉所有键，回到待机
            self.smooth.reset()
            if self._left_down:
                st.left_event = "up"
            if self._right_down:
                st.right_event = "up"
            self._left_down = self._right_down = False
            self._left_cnt.reset()
            self._right_cnt.reset()
            self.mode = MODE_IDLE
            st.mode = MODE_IDLE
            st.mode_cn = MODE_CN[MODE_IDLE]
            return st

        self.lost_since = None
        st.hand_found = True
        st.lost_ms = 0

        # ---------------- 平滑 ----------------
        pts = self.smooth.update(hand.points)
        self.last_points = pts
        plen = palm_length(pts)
        fingers = fingers_up(pts, self.cfg)

        st.fingers = fingers
        st.palm_len = plen
        st.pinch_index = tip_gap_ratio(pts, THUMB_TIP, INDEX_TIP, plen)
        st.pinch_middle = tip_gap_ratio(pts, THUMB_TIP, MIDDLE_TIP, plen)

        palm_pt = pts[[0, 5, 9, 13, 17]].mean(axis=0)
        st.palm = (float(palm_pt[0]), float(palm_pt[1]))

        # ---------------- 捏合 → 点击 ----------------
        # 按下用 PINCH_ON，维持用 PINCH_OFF（滞回）；同时要求「另一个手指确实更远」，
        # 否则拇指捏中指时食指也凑得近，会误判成左键。
        near = self.cfg.PINCH_NEAR_RATIO
        fist = not (fingers[1] or fingers[2] or fingers[3] or fingers[4])

        li, lm = st.pinch_index, st.pinch_middle
        want_left = li < (self.cfg.PINCH_OFF if self._left_down else self.cfg.PINCH_ON) and lm > li * near
        want_right = lm < (self.cfg.PINCH_OFF if self._right_down else self.cfg.PINCH_ON) and li > lm * near

        # 握拳时拇指常压在食指侧面，两个指尖离得很近，会被误判成捏合。
        # 握拳是「冻结」手势，绝不能顺带点出一下左键。
        if fist:
            want_left = want_right = False

        left = self._left_cnt.update(want_left, self._left_down)
        right = self._right_cnt.update(want_right, self._right_down)

        # 预锁：拇指刚开始往食指靠，就把光标冻住。
        # 等「确认捏上」再锁已经晚了——那 150ms 里手在动，落点能偏出上百像素。
        #
        # 判据是「两帧累计靠拢 0.06」，不是「当前够近」也不是「单帧在缩小」：
        # 单帧噪声就有 0.02，用单帧会把静止的手抖误判成要点，光标每 200ms 卡一次。
        self._li_hist.append(li)
        self._lm_hist.append(lm)
        if fist:
            self._pre_until = 0.0
        elif len(self._li_hist) == self._li_hist.maxlen and (
            (li < self.cfg.PINCH_PRE and self._li_hist[0] - li > 0.06)
            or (lm < self.cfg.PINCH_PRE and self._lm_hist[0] - lm > 0.06)
        ):
            self._pre_until = now + 0.20
        st.pre_lock = now < self._pre_until

        if left != self._left_down:
            st.left_event = "down" if left else "up"
        if right != self._right_down:
            st.right_event = "down" if right else "up"

        self._left_down, self._right_down = left, right
        st.left_down, st.right_down = left, right

        # ---------------- 指数 → 模式 ----------------
        if left or right:
            # 捏着的时候必须能拖拽，不管手指算出来是什么姿势
            raw = MODE_MOVE
        else:
            raw = self._decide(fingers)

        if raw != self.mode:
            if raw == self._mode_cand:
                self._mode_count += 1
            else:
                self._mode_cand = raw
                self._mode_count = 1
            if self._mode_count >= self.cfg.MODE_CONFIRM:
                self.mode = raw
                self._mode_count = 0
                self._mode_cand = raw
        else:
            self._mode_cand = raw
            self._mode_count = 0

        st.mode = self.mode
        st.mode_cn = MODE_CN.get(self.mode, "")

        # ---------------- 控制点 ----------------
        if self.mode == MODE_MOVE:
            p = pts[INDEX_TIP]
            st.point = (float(p[0]), float(p[1]))
        elif self.mode == MODE_SCROLL:
            # 两指中点比单指稳，滚轮不需要精确位置
            p = (pts[INDEX_TIP] + pts[MIDDLE_TIP]) * 0.5
            st.point = (float(p[0]), float(p[1]))

        return st

    # ------------------------------------------------------------------
    def _decide(self, fingers: List[bool]) -> str:
        """
        fingers 顺序：拇指、食指、中指、无名、小指。

        锁定用「食指 + 小指」：伸小指时食指位置完全不动，光标在位移发生前
        就冻住了。拇指被排除在外的原因是它平时就爱外张，判据再怎么调都容易
        误触，而小指平时不会自己翘起来。
        """
        thumb, i, m, r, p = fingers
        if not (i or m or r or p):
            # 握拳 = 抬起鼠标。光标冻住，手可以随便挪位置、放下歇着
            return MODE_FREEZE
        if i and not m and not r and p:
            # 食指 + 小指 = 暂停锁定，光标冻住，手可以整个收回桌面
            return MODE_LOCK
        if i and not m and not r and not p:
            return MODE_MOVE
        if i and m and r and p:
            return MODE_PAUSE
        if i and m and not r and not p:
            return MODE_SCROLL
        return MODE_IDLE
