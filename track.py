# -*- coding: utf-8 -*-
"""
track.py — 手部追踪层
=====================

只做一件事：画面进，21 个关键点出。不认识鼠标、不认识手势语义，
可以整个文件拷到别的项目里直接用。

    MediaPipe HandLandmarker
            ↓
        21 个像素坐标
            ↓
    EMA 平滑 / 五指伸屈判定 / 捏合距离

为什么要用「指节夹角 + 指尖离腕距离」判手指，而不是常见的
「比较指尖和指节 y 坐标」：摄像头是斜视的，手稍微转一下 y 关系就反转，
那种写法会把横放的手判成握拳。夹角判据对旋转和远近都不敏感。
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from config import MODEL_PATH, MODEL_REUSE_DIRS, MODEL_URL

# MediaPipe 底层会把构建、加速器注册这些日志全打出来，压掉只留错误
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("LITERT_MIN_LOG_LEVEL", "3")

try:
    # MediaPipe 1.x 的 LiteRT 后端走 absl 日志，光设环境变量压不住
    from absl import logging as _absl_logging

    _absl_logging.set_verbosity(_absl_logging.ERROR)
except Exception:  # noqa: BLE001
    pass

try:
    import mediapipe as mp
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision

    MEDIAPIPE_OK = True
    MEDIAPIPE_ERR = ""
except Exception as _e:  # noqa: BLE001
    mp = None
    _mp_python = None
    _mp_vision = None
    MEDIAPIPE_OK = False
    MEDIAPIPE_ERR = repr(_e)


# --------------------------------------------------------------------------
# 21 个关键点的索引约定（MediaPipe 固定，不要改）
# --------------------------------------------------------------------------
WRIST = 0
THUMB = (1, 2, 3, 4)      # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)

THUMB_TIP = THUMB[3]      # 4
INDEX_TIP = INDEX[3]      # 8
MIDDLE_TIP = MIDDLE[3]    # 12

FOUR_FINGERS = (("index", INDEX), ("middle", MIDDLE), ("ring", RING), ("pinky", PINKY))

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class Hand:
    """一帧的手部观测结果。"""
    points: np.ndarray            # (21, 2) 像素坐标 float32
    handedness: str = "Right"
    score: float = 0.0


# --------------------------------------------------------------------------
# 几何工具
# --------------------------------------------------------------------------
def angle_at(a, b, c) -> float:
    """顶点 b 处的夹角，单位度。"""
    ba = np.asarray(a, np.float32) - np.asarray(b, np.float32)
    bc = np.asarray(c, np.float32) - np.asarray(b, np.float32)
    na = float(np.linalg.norm(ba))
    nc = float(np.linalg.norm(bc))
    if na < 1e-6 or nc < 1e-6:
        return 0.0
    cos = float(np.dot(ba, bc) / (na * nc))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def palm_length(pts: np.ndarray) -> float:
    """
    腕 → 中指根的距离，作为这一帧的「尺度基准」。

    手离摄像头远，整只手在画面里就小，指尖间距自然也小。所有阈值都用
    这个长度归一化，远近就能用同一套参数，不用每次把手举到固定距离。
    """
    return float(np.linalg.norm(pts[MIDDLE[0]] - pts[WRIST]))


def tip_gap_ratio(pts: np.ndarray, tip_a: int, tip_b: int, palm_len: float) -> float:
    """两个指尖的距离 ÷ 掌长。捏合判定就看这个值。"""
    d = float(np.linalg.norm(pts[tip_a] - pts[tip_b]))
    return d / max(palm_len, 1e-3)


def fingers_up(pts: np.ndarray, cfg) -> List[bool]:
    """
    返回 [拇指, 食指, 中指, 无名, 小指] 是否伸直。

    四指：指节夹角够大 **且** 指尖比指节离腕更远。
    拇指方向朝侧面，用 IP 关节夹角 + 指尖外移单独判。
    """
    wrist = pts[WRIST]
    out: List[bool] = []

    ang = angle_at(pts[THUMB[1]], pts[THUMB[2]], pts[THUMB[3]])
    d_tip = float(np.linalg.norm(pts[THUMB[3]] - wrist))
    d_ip = float(np.linalg.norm(pts[THUMB[2]] - wrist))
    out.append(bool(ang > cfg.THUMB_ANGLE and d_tip > d_ip * 1.02))

    for name, (mcp, pip, dip, tip) in FOUR_FINGERS:
        ang = angle_at(pts[mcp], pts[pip], pts[tip])
        d_tip = float(np.linalg.norm(pts[tip] - wrist))
        d_pip = float(np.linalg.norm(pts[pip] - wrist))
        # 小指短一截，用和其它三指相同的阈值会经常漏判成弯着
        if name == "pinky":
            out.append(bool(ang > cfg.PINKY_ANGLE and d_tip > d_pip * cfg.PINKY_FAR_RATIO))
        else:
            out.append(bool(ang > cfg.FINGER_ANGLE and d_tip > d_pip * cfg.FINGER_FAR_RATIO))

    return out


class EmaSmoother:
    """指数滑动平均。压掉关键点抖动，代价是引入一点延迟。"""

    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.prev: Optional[np.ndarray] = None

    def reset(self):
        self.prev = None

    def update(self, pts: np.ndarray) -> np.ndarray:
        cur = np.asarray(pts, np.float32)
        if self.prev is None or self.prev.shape != cur.shape:
            self.prev = cur.copy()
        else:
            self.prev = self.alpha * cur + (1.0 - self.alpha) * self.prev
        return self.prev


# --------------------------------------------------------------------------
# 模型文件准备
# --------------------------------------------------------------------------
def ensure_model(path: str = MODEL_PATH, url: str = MODEL_URL) -> bool:
    """
    三级兜底，换台机器也不用手动准备：
    1. 目标路径已有 → 直接用
    2. 旧目录 / 项目内已有 → 拷过去（离线也能跑）
    3. 都没有 → 联网下一份
    """
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        return True

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception as e:  # noqa: BLE001
        print(f"[错误] 无法创建模型目录：{e}")
        return False

    for d in MODEL_REUSE_DIRS:
        src = os.path.join(d, "hand_landmarker.task")
        if os.path.exists(src) and os.path.getsize(src) > 100_000:
            try:
                shutil.copy2(src, path)
                print(f"[信息] 已复用本地模型：{src}")
                return True
            except Exception:
                pass

    try:
        import urllib.request

        print("[信息] 未找到手部模型，正在下载（约 7.5 MB）……")
        urllib.request.urlretrieve(url, path)
        print(f"[信息] 模型已保存到 {path}")
        return os.path.exists(path)
    except Exception as e:  # noqa: BLE001
        print(f"[错误] 模型下载失败：{e}")
        print(f"       请手动下载：{url}")
        print(f"       保存为：{path}")
        return False


# --------------------------------------------------------------------------
# MediaPipe 封装
# --------------------------------------------------------------------------
@contextlib.contextmanager
def _quiet_stderr():
    """
    临时把 fd 2 指向空设备。

    MediaPipe 1.x 的 LiteRT 在创建解释器时直接把 `INFO: [environment.cc]`
    这类日志写进 fd 2，走的是 C++ 层，Python 的 logging 和 GLOG 环境变量
    都拦不住。启动时刷十几行，看着像报错，所以只在创建模型这一小段静音，
    恢复之后真正的错误照样能看到。
    """
    try:
        fd = sys.stderr.fileno()
    except Exception:  # noqa: BLE001
        yield
        return

    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(devnull)
        os.close(saved)


class HandTracker:
    """HandLandmarker（Tasks API）封装，只负责吐关键点。

    注意：MediaPipe 1.x 已经移除了 mp.solutions.hands 这套旧接口，
    必须走 mediapipe.tasks。网上大部分教程还是旧写法，照抄会直接报错。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._detector = None
        self._last_ts = 0
        if not MEDIAPIPE_OK:
            return
        if not ensure_model():
            return

        base = _mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = _mp_vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=_mp_vision.RunningMode.VIDEO,
            num_hands=cfg.MAX_HANDS,
            min_hand_detection_confidence=cfg.MIN_DETECT,
            min_hand_presence_confidence=cfg.MIN_DETECT,
            min_tracking_confidence=cfg.MIN_TRACK,
        )
        with _quiet_stderr():
            self._detector = _mp_vision.HandLandmarker.create_from_options(options)

    @property
    def available(self) -> bool:
        return self._detector is not None

    def process(self, rgb: np.ndarray) -> Optional[Hand]:
        if self._detector is None:
            return None

        h, w = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        # VIDEO 模式要求时间戳严格递增，撞到同一毫秒就手动 +1
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        res = self._detector.detect_for_video(image, ts)
        if not res.hand_landmarks:
            return None

        lm = res.hand_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        label, score = "Right", 0.0
        if res.handedness:
            cat = res.handedness[0][0]
            label = cat.category_name or "Right"
            score = float(cat.score)
        return Hand(points=pts, handedness=label, score=score)

    def close(self):
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None
