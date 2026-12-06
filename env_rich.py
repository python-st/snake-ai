"""更宽观测的变体: 在 14 维基础上加 5x5 局部视野 (共 39 维)。

只用于实验对比, 不改动 env.py 的 14 维规格。
"""
from __future__ import annotations

import numpy as np

from env import SnakeEnv

# 39 = 14 (env.py 的原观测) + 25 (5x5 局部视野)。
# 写成 14 + 25 而不是 39: 前半段的规格变了这里能自动跟上, 也提醒读者这 39 位是两段拼起来的。
OBS_DIM_RICH = 14 + 25


# 用继承而不是去改 env.py: 14 维是主实验的基线, 39 维只是对照, 两边规则/奖励必须逐字一致,
# 继承能保证除了观测以外一个字节都不差 (否则"多了 25 维"和"规则变了"就混在一起没法归因)。
class RichSnakeEnv(SnakeEnv):
    obs_dim = OBS_DIM_RICH

    # 覆写 _obs 就等于换掉了整套观测生成: reset() / step() 都只通过它取观测, 别处不用改。
    # 坑: 本类只对 obs_mode="vector" 成立 —— grid 模式下 super()._obs() 返回 (4, size, size) 的数组,
    # 与下面 25 维的 view 根本拼不起来 (np.concatenate 会直接报维度错), 不会悄悄出错但会直接崩。
    def _obs(self) -> np.ndarray:
        base = super()._obs()
        hx, hy = self.body[0]
        body = set(self.body)
        # 视野以头为中心: 外层 dy 从 -2 到 +2 (y 向下, 所以先扫上方), 内层 dx 从 -2 到 +2。
        # 展开顺序本身无所谓, 只要训练和部署一致; 但换顺序等于换了每一位的含义, 已有权重立刻作废。
        view = np.zeros(25, dtype=np.float32)
        i = 0
        # 半径 2 是折中: 半径 1 看不见两格外的墙/自己的尾巴, 半径 3 会让维度涨到 49,
        # 与 14 维主观测的维度差太大, 学同样好需要更多样本。
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                x, y = hx + dx, hy + dy
                # 越界记 1.0 (墙), 与 _obs 里"危险 = 越界或撞身体"的约定保持一致:
                # 让网络直接在输入里看到墙在哪, 不必自己从坐标去推边界。
                if not (0 <= x < self.size and 0 <= y < self.size):
                    view[i] = 1.0
                # 头所在格不标: 它恒在中心, 永远为 1 只会白占一位, 还会把周围的局部模式盖住。
                elif (x, y) in body and (x, y) != (hx, hy):
                    view[i] = 1.0
                i += 1
        # 拼成 39 维: 前 14 位与 env.py 完全同序, 所以同一个策略只吃前 14 位就能做退化对照。
        return np.concatenate([base, view])
