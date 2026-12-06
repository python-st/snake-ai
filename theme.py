"""三个界面共用的配色: 蛇头 / 蛇身渐变 / 果子 / 毒果。

蛇身渐变只能落在绿色-青色区间, 因为毒果是紫色 —— 早先渐变尾巴偏蓝紫, 和毒果撞色, 看不出哪块是毒果。
"""

from __future__ import annotations

HEAD = "#f7d94c"       # 蛇头: 亮黄
HEAD_EYE = "#2b2f17"   # 瞳孔: 深色, 用来指示朝向
FOOD = "#eb5050"       # 果子: 红
POISON = "#c13bec"     # 毒果: 紫
POISON_MARK = "#ffe9ff"  # 毒果上打叉, 保证一眼认出来

HEAD_RGB = (247, 217, 76)
HEAD_EYE_RGB = (43, 47, 23)
FOOD_RGB = (235, 80, 80)
POISON_RGB = (193, 59, 236)
POISON_MARK_RGB = (255, 233, 255)


def body_color(i: int, n: int) -> str:
    """蛇身第 i 格 (0 = 头) 的颜色: 亮青绿 -> 墨绿, 不进入紫色区间。

    渐变要给"方向感": 头端亮、尾端暗, 一眼能看出哪头是前。
    """
    t = 0.0 if n <= 1 else min(1.0, i / (n - 1))
    r = int(130 + (24 - 130) * t)
    g = int(232 + (120 - 232) * t)
    b = int(150 + (86 - 150) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def body_color_rgb(i: int, n: int) -> tuple[int, int, int]:
    t = 0.0 if n <= 1 else min(1.0, i / (n - 1))
    return (int(130 + (24 - 130) * t), int(232 + (120 - 232) * t), int(150 + (86 - 150) * t))


def head_eye_offset(direction: int, frac: float = 0.2) -> tuple[float, float]:
    """瞳孔相对格子中心的偏移(以格宽为单位), direction: 0=上 1=右 2=下 3=左。

    画两个瞳孔(横排或竖排)容易糊, 这里只画一个"朝前"的瞳孔 + 一个反向的暗边,
    在小格子上也能看出头往哪边走。
    """
    return {0: (0.0, -frac), 1: (frac, 0.0), 2: (0.0, frac), 3: (-frac, 0.0)}.get(direction, (0.0, 0.0))
