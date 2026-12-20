# -*- coding: utf-8 -*-
"""
config.py — 所有可调参数
========================

调手感只改这个文件。每个参数后面都写了「调大 / 调小会发生什么」，
不用去翻业务代码。

颜色统一用 RGB（渲染层内部 RGB，最后交给 OpenCV 显示时才转 BGR）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _local_appdata() -> str:
    return os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")


def _cache_dir() -> str:
    return os.path.join(_local_appdata(), "GestureMouse")


# MediaPipe 的 C++ 层用窄字符打开模型，认不了中文路径。
# 模型统一放英文缓存目录，和项目放在哪个盘、叫什么名字都无关。
MODEL_PATH = os.path.join(_cache_dir(), "hand_landmarker.task")

# 已经下过模型的旧目录，可以直接复制过来，省一次联网
MODEL_REUSE_DIRS = (
    os.path.join(_local_appdata(), "GestureSnake"),
    os.path.join(HERE, "models"),
)

FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",    # 黑体
    r"C:\Windows\Fonts\simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)


def find_font() -> str:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return ""


@dataclass
class Config:
    # ---------------- 摄像头 ----------------
    CAMERA_INDEX: int = 0
    FRAME_W: int = 640                     # 小一点推理更快，手势识别用不到高分辨率
    FRAME_H: int = 480
    MIRROR: bool = True                    # 镜像，否则手往左光标往右
    WINDOW: str = "Gesture Mouse"          # 窗口标题只能英文，cv2 不认中文

    # ---------------- MediaPipe ----------------
    MAX_HANDS: int = 1
    MIN_DETECT: float = 0.60
    MIN_TRACK: float = 0.60

    # ---------------- 关键点平滑 ----------------
    SMOOTH_ALPHA: float = 0.55             # 调小更稳但更迟钝，调大更跟手但更抖

    # ---------------- 手指判据 ----------------
    FINGER_ANGLE: float = 150.0            # 指节夹角大于此值算伸直
    THUMB_ANGLE: float = 142.0
    FINGER_FAR_RATIO: float = 1.10         # 指尖要比指节离腕更远
    PINKY_ANGLE: float = 143.0             # 小指比其它三指松一点，指节短、容易被漏判
    PINKY_FAR_RATIO: float = 1.02          # 小指指尖离腕的距离只要略超过指节就算伸直

    # ---------------- 捏合（点击） ----------------
    # 距离都除以「掌长」做归一化，手离摄像头远近都能用同一个阈值
    PINCH_ON: float = 0.34                 # 小于此比例算捏上
    PINCH_OFF: float = 0.46                # 大于此比例算松开（滞回，防抖）
    PINCH_PRE: float = 0.58                # 拇指靠近到这个距离就先冻结光标（预热锁）
    PINCH_CONFIRM: int = 2                 # 连续 N 帧才确认，防误触
    PINCH_NEAR_RATIO: float = 1.35         # 谁更近算谁，另一个必须比它远这么多倍

    # ---------------- 光标映射（相对模式） ----------------
    # 手在 640x480 的画面里能舒服移动的范围只有 300px 左右，
    # 要推动 2880px 宽的屏，增益必须够大，否则手要横扫整个画面。
    GAIN_MIN: float = 2.60                 # 慢速时增益：小=精细，但覆盖大屏更费劲
    GAIN_MAX: float = 8.50                 # 快速时增益：大=甩得开，但抖动会被放大
    ACCEL_EXP: float = 0.80                # 调小=中低速就拿满增益，更省力
    V_REF: float = 700.0                   # 手速达到这个值就吃满 GAIN_MAX（画面 px/s）
    V_FREEZE: float = 28.0                 # 手速低于此值视为静止，光标完全不动（压抖动）

    # ---------------- 绝对模式 ----------------
    ABS_MARGIN: float = 0.06               # 画面边缘留白比例，手不用伸到极限

    # ---------------- 滚轮 ----------------
    SCROLL_STEP: float = 26.0              # 手移动多少像素滚一格
    SCROLL_INVERT: bool = False            # 手抬高往上滚还是往下滚

    # ---------------- 时序 ----------------
    LOST_RELEASE_MS: int = 1000            # 手离开这么久，自动松开所有按键
    MODE_CONFIRM: int = 3                  # 模式切换连续 N 帧才认

    # ---------------- 安全 ----------------
    SHADOW_ON_START: bool = True           # 启动先进影子模式，只画不控
    CURSOR_CLAMP: int = 2                  # 光标离屏幕边缘留几像素

    # ---------------- 界面 ----------------
    VIEW_W: int = 960
    VIEW_H: int = 540
    C_BG: tuple = (10, 13, 18)
    C_PANEL: tuple = (18, 23, 31)
    C_TEXT: tuple = (238, 242, 248)
    C_MUTED: tuple = (126, 138, 155)
    C_LINE: tuple = (46, 54, 68)
    C_ACCENT: tuple = (0, 214, 255)
    C_OK: tuple = (90, 220, 150)
    C_WARN: tuple = (255, 190, 70)
    C_DANGER: tuple = (255, 92, 92)
    C_HAND: tuple = (120, 200, 255)

    FONT: str = field(default_factory=find_font)


CFG = Config()
