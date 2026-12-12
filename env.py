"""16x16 贪吃蛇环境 (纯 numpy, 无外部依赖)。

规则
----
* 画布 16x16, 初始身体长度 5
* 普通果子: 身体 +1 格
* 毒果  : 身体 -3 格; 缩完长度 < 3 直接死亡
* 撞墙 / 撞自己 / 长度 < 3: 死亡
* 动作 4 个: 0=上 1=右 2=下 3=左; 反向动作被忽略 (保持原方向)

奖励 (按用户规格; 每个数字都是构造参数, 全部可调)
------------------------------------------------
每一步的奖励 = step_penalty + 下列各项之和 (通常同时只有 1~2 项非零)。

事件                 值        参数              精确触发条件
-------------------- --------- ----------------- --------------------------------------------
吃到果子             +8.0      reward_food       头走进果子格的那一步, 只给一次 (原 5.0, 按需求提高到 8.0)
长度突破本局纪录     +8.0      reward_record     该步结束后 len(body) > 本局历史最大长度。
                                                 max_len 只增不减, 所以"新纪录"每局每个长度只触发一次;
                                                 毒果缩身之后长回纪录以内不再给 (这是有意的)
死亡                 -3.0      reward_death      撞墙 / 撞自己 / 毒果缩完 < min_len。
                                                 该步**只给这一项**, 不再叠加距离塑形
靠近好果子           +0.5/格   shape_food        本步曼哈顿距离减少的格数 × 0.5; 远离给 0 (不是给负);
离果子近就 +一点      +k/步     proximity_food    每步 k*(1-d/dmax): 贴身≈+k, 最远≈0 (默认 0 = 关);
                                                 与上一行独立: 一个奖励"变化", 一个奖励"现状"
                                                 吃到果子那一步跳过 (果子已重生, 差值无意义)
靠近坏果子           -0.1/格   shape_poison      同上但系数为负: 只在"向毒果方向走"时扣;
                                                 毒果被吃掉那步跳过; 棋盘上没有毒果时不给
吃毒果本体           -3.0      reward_poison     头走进毒果格且缩完仍存活; 若缩死则只给 -3 (不再叠加)
每步固定            0.0       step_penalty      默认 0; 调正 = 逼它尽快吃, 但会牺牲安全性
可达空间变化         0.0       shape_space       默认关闭; 打开则为"可达空格数变化 × 系数"

为什么是这几个量级 (相对关系比绝对值更重要):
* 一次"吃果子 + 长一格"通常同时触发 +8 与 +8 = +16, 所以**成长是主信号**, 距离塑形只是引导。
  唯一例外: 毒果缩过身之后长回旧纪录内, 那次只有 +8。
* 死亡 -3 只相当于 0.23 次成长。后果是策略偏激进: 只要一次冒险的成功率高于 3/16 ≈ 19%,
  期望上就值得赌。想让它更保守, 把 reward_death 调到 -8 ~ -10, 或调高 reward_record。
* 距离塑形 0.5/格 大约是一步的 1/26 个果子, 足够打破"原地打转"的僵局, 又不足以盖过吃果子。
* 吃毒果 -3 与撞墙同价, 但**不致命**: 它拿走 3 格 (≈3 个果子的成长), 还会让本局纪录奖励
  在后续长回来时不再触发。所以"吃毒果"在期望收益上一定是亏的, -3 只是把这份隐性亏损显式化。
* 实测占比 (20 局贪婪、早期 -0.5 权重): 果子 601 次 +3005 / 长度突破 540 次 +4320 /
  靠近好果子 6500 步 +3250 / 靠近坏果子 -347.8 / 吃毒果 23 次 -11.5 / 死亡 20 次 -60,
  合计约 +10,156 摊到 7,696 步 ≈ +1.32/步 —— 塑形约占信号量的 1/3, 不是零头也不是主体。
* γ=0.99 下 +16 衰减到 100 步后只剩 5.9, 所以"长程规划"仍然有回报, 不会因为奖励大就被 gamma 吃光。

观测 14 维 (float32)
--------------------
0..2   前方 直/右/左 一格是否危险 (越界或撞身体)
3..5   前方 直/右/左 两格是否危险
6..9   当前朝向 one-hot (上/右/下/左)
10..13 果子相对头的位置 one-hot (上/下/左/右, 可同时为 1)
"""

# 坐标系约定 (全文件统一, 也与 numpy 网格的下标方向一致):
#   x 向右增大, y 向下增大; 于是 (0, -1) 是"上", (0, +1) 是"下"。
#   按 (x, y) 存坐标, 但写网格观测时用 grid[通道, y, x] (行=y, 列=x),
#   写成 [x, y] 不会报错, 只会让画面上下/左右翻转。
# 动作编号 0/1/2/3 = 上/右/下/左, 恰好是一圈顺时针, 所以"右转"= (d+1)%4, "左转"= (d-1)%4,
# "反向"= (d+2)%4, 这三个式子后面到处在用, 别改 DIRS 的顺序。

from __future__ import annotations

import numpy as np

# 索引本身就是动作 id, 顺序即顺时针: 0=上 1=右 2=下 3=左。
DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # 上 右 下 左
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3

# 14 维向量观测, 逐位含义 (与 _obs() 的写入顺序严格绑定; 换顺序等于让已有权重失效):
#   0 直前 1 格危险   1 右转 1 格危险   2 左转 1 格危险    <- 循环 dist=1
#   3 直前 2 格危险   4 右转 2 格危险   5 左转 2 格危险    <- 循环 dist=2
#     "危险" = 越界或撞身体。只看 2 格是取舍: 1 格管"马上撞", 2 格给一点提前量,
#     再往后壁/身仍在, 信息量被稀释而维度翻倍。
#   6..9  当前朝向 one-hot: 6=上 7=右 8=下 9=左
#   10 果子在头的上方   11 果子在头的下方
#   12 果子在头的左方   13 果子在头的右方
#     10..13 是两组独立的符号比较, 允许同时为 1 (果子在斜向), 也可能全 0 (果子不存在)。
OBS_DIM = 14
N_ACTIONS = 4


class SnakeEnv:
    obs_dim = OBS_DIM

    def __init__(
        self,
        size: int = 16,
        init_len: int = 5,
        min_len: int = 3,
        seed: int = 0,
        p_poison: float = 0.35,
        # ---- 奖励参数 (语义与触发条件见文件头"奖励"表) ----
        # 名字与含义一一对应, 命令行在 train.py / watch_train.py 里用 --r-* 透传。
        # reward_* = 事件级 (吃到/死亡), shape_* = 逐步级 (距离/空间), 两类混用会让 credit assignment 变难:
        # 事件级量大而稀疏, 逐步级量小而稠密, 这就是为什么后者系数要小两个数量级。
        reward_food: float = 8.0,
        # 吃毒果本体: 与"撞墙死了"同量级 (-3)。毒果不是普通失误 —— 它一次拿走 3 格成长
        # (约 3 个果子的收益), 还给不出任何回报; 早期 -0.5 时它和"少走一格"差不多价, 策略没有理由躲。
        reward_poison: float = -3.0,
        reward_death: float = -3.0,
        shape_food: float = 0.5,
        shape_poison: float = -0.1,
        # 绝对距离奖励 (用户要求: "离果子近就奖励一小点")。
        # 与 shape_food 的区别: shape_food 奖励"这一步靠近了"(差分), 它奖励"当前就贴着"(绝对)。
        # 每步给 proximity_food * (1 - d/dmax): 贴身 ≈ full, 最远 ≈ 0, 单调可导。
        # 默认 0 = 关闭, 老实验与既有断言完全不受影响。
        proximity_food: float = 0.0,
        reward_record: float = 8.0,
        # 撞自己单独惩罚: 实测 62% 的死因是自围死, 而撞墙只占 37%。
        # 两者合成一个 reward_death 时, "把身体走成死结"和"一步没刹住撞墙"被同等对待,
        # 策略就没有理由优先修正前者 —— 而前者恰恰是长蛇阶段的主要失败模式。
        reward_death_self: float = -5.0,
        # 死亡时的"达标奖励": 本局成绩 >= history_best × ratio 时, 额外给 history_best × gain。
        # 目的是不让一局打到历史最高 85% 的好局被当成纯失败 (死一次 -3 ~ -5) 惩罚掉。
        # ratio=0.85 / gain=0.15 对应"历史最高 − 历史最高×85%"的字面实现。
        bonus_best_ratio: float = 0.85,
        bonus_best_gain: float = 0.15,
        history_best: int = 0,
        # ---- 参考 snake-ai-master (Apache-2.0) 的三个设计, 默认全关, 不改变现有行为 ----
        # 那边把"进度"直接写进奖励幅度: 蛇越短死亡越惨, 蛇越长吃果子越值钱。理由很实在 ——
        # 小网络传不动几十步后的回报, 与其指望值函数算清"少活 200 步的代价", 不如当场给。
        # ---- 得分驱动的幅度缩放 (需求: 分越高, 奖励越大、惩罚越小) ----
        # progress = min(1, 得分 / score_ref)
        #   奖励侧 ×(1 + score_reward_gain × progress): 越往后每口果子/纪录奖励越值钱
        #   惩罚侧 ×(1 - score_penalty_shrink × progress): 越往后死一次越便宜 (下限 0.05, 不允许免费自杀)
        # 注意: 得分 0 时两个系数都是 1.0, 所以老实验的数值与断言完全不受影响。
        # 奖励整体缩放: 只改价值尺度, 不改任何奖励项之间的比例, 所以最优策略不变。
        # 为什么需要: 我们的奖励是 O(10) 量级 (一次成长 +16), 而 Huber δ=1 在误差 ~40 时处于线性区,
        # 梯度大小与误差无关 -> 长期等于用一个没收敛的大步长去追一个越来越大的目标,
        # 实测 Q 均值从 38 一路涨到 83、评估从 4.25 掉到 1.15。缩到 O(1) 后 δ=1 才回到二次区。
        reward_scale: float = 1.0,
        score_ref: float = 50.0,
        score_reward_gain: float = 1.0,
        score_penalty_shrink: float = 0.7,
        death_scale_len: float = 0.0,   # 死亡惩罚倍数 = 1 + k*(空格数/初始可长格数), k>0 时短蛇死更重
        food_scale_len: float = 0.0,    # 果子奖励倍数 = 1 + k*长度/总格数, k>0 时长蛇吃更值钱
        shape_symmetric: bool = False,  # 距离塑形对称: 远离也扣分(参考实现是 ±1/长度*0.1)
        shape_space: float = 0.0,
        step_penalty: float = 0.0,
        patience: int = 100,
        allow_reverse: bool = False,
        obs_mode: str = "vector",
    ):
        # size>=6 保证出生点两侧都有余量放下初始身体; min_len>=1 保证"长度 < min_len 即死"
        # 这条判定不会退化成一个负数阈值 (那样毒果永远杀不死蛇)。
        assert size >= 6 and init_len >= min_len >= 1
        self.size = int(size)
        self.init_len = int(init_len)
        self.min_len = int(min_len)
        self.rng = np.random.default_rng(seed)
        self.p_poison = float(p_poison)
        self.reward_food = float(reward_food)
        self.reward_poison = float(reward_poison)
        self.reward_death = float(reward_death)
        self.shape_food = float(shape_food)
        self.proximity_food = float(proximity_food)
        # 曼哈顿距离的理论上界 (格子 n*n, 对角最远 2*(n-1)), 用来把距离归一化到 0~1
        self.max_dist = 2 * (self.size - 1) if self.size > 1 else 1
        self.shape_poison = float(shape_poison)
        self.reward_record = float(reward_record)
        self.reward_death_self = float(reward_death_self)
        self.bonus_best_ratio = float(bonus_best_ratio)
        self.bonus_best_gain = float(bonus_best_gain)
        # 跨回合的历史最高分, reset() 不清零 (它是"训练史"而不是"本局状态")
        self.history_best = int(history_best)
        self.shape_space = float(shape_space)
        self.reward_scale = float(reward_scale)
        self.score_ref = max(1.0, float(score_ref))
        self.score_reward_gain = float(score_reward_gain)
        self.score_penalty_shrink = float(score_penalty_shrink)
        self.death_scale_len = float(death_scale_len)
        self.food_scale_len = float(food_scale_len)
        self.shape_symmetric = bool(shape_symmetric)
        self.cells = self.size * self.size
        self.step_penalty = float(step_penalty)
        self.patience = int(patience)
        self.allow_reverse = bool(allow_reverse)
        # 两种观测: vector = 14 维手写特征 (喂 MLP), grid = 4x16x16 通道图 (喂 CNN)。
        # 形状只在构造时决定一次, 上层按 obs_shape 选 policy, 训练循环不必关心具体是哪一种。
        assert obs_mode in ("vector", "vector_poison", "grid", "flat"), obs_mode
        self.obs_mode = obs_mode
        if obs_mode == "grid":
            self.obs_shape = (4, self.size, self.size)
        elif obs_mode == "flat":
            # 整个棋盘摊平成 256 维 (16*16): 每格一个编码, 于是"看得到整张棋盘"。
            # 编码: 0=空, +0.5=蛇身, +1.0=蛇头, -1.0=果子, -0.5=毒果。
            # 代价: MLP 失去卷积的平移不变性, 只能靠权重硬记位置 —— 所以它比 CNN 更吃数据。
            self.obs_shape = (self.size * self.size,)
        elif obs_mode == "vector_poison":
            # 14 维 + 4 维毒果相对方向。实测: 不把毒果放进观测时, 把惩罚从 -0.5 加到 -3
            # 对"吃毒果次数"毫无影响(50 vs 69 次/60局) —— 看不见的东西罚再重也学不会。
            self.obs_shape = (OBS_DIM + 4,)
        else:
            self.obs_shape = (OBS_DIM,)
        # 展平后的长度 (grid 就是 4*16*16=1024): 经验回放按这个维度存状态, 所以它是自描述的一部分。
        self.obs_dim = int(np.prod(self.obs_shape))

        # 不变量: body[0] 恒为蛇头, 末尾是尾巴。前进一格就是 insert(0, 新头) (+ 视情况 pop 尾巴)。
        self.body: list[tuple[int, int]] = []
        self.dir = RIGHT
        self.food: tuple[int, int] | None = None
        self.poison: tuple[int, int] | None = None
        # 本局到达过的最大长度, 只增不减 (reset 时归位); "破纪录"奖励靠它判触发。
        self.max_len = int(init_len)
        self.steps = 0
        self.steps_since_food = 0
        self.score = 0
        self.reset()

    # ---------------------------------------------------------------- helpers
    def _free_cells(self) -> list[tuple[int, int]]:
        # 用 set 判占用而不是线性扫 body: 单局长度可以到 200+, 而抽果子/渲染都要反复查。
        taken = set(self.body)
        if self.food is not None:
            taken.add(self.food)
        if self.poison is not None:
            taken.add(self.poison)
        return [(x, y) for x in range(self.size) for y in range(self.size) if (x, y) not in taken]

    def _spawn_cell(self) -> tuple[int, int] | None:
        # 空格里均匀抽一个 (不按距离加权): 保持环境无偏, 难度交给毒果概率和惩罚系数控制,
        # 不做"果子别生得太远"之类的隐式调参。
        free = self._free_cells()
        if not free:
            return None
        return free[int(self.rng.integers(len(free)))]

    def _maybe_spawn_poison(self) -> None:
        # 毒果最多 1 个, 且在"吃到果子 / reset"这类稀疏时刻按 p_poison 掷骰子补生 ——
        # 每步都掷的话毒果会几乎恒在, 难度失控; 只在事件点掷, 玩家吃到的东西数量才和毒果数量可比。
        if self.poison is None and self.rng.random() < self.p_poison:
            self.poison = self._spawn_cell()

    def _area(self, cell: tuple[int, int]) -> int:
        """从 cell 出发能走到的空格数 (身体和毒果算障碍)。"""
        blocked = set(self.body)
        if self.poison is not None:
            blocked.add(self.poison)
        blocked.discard(cell)
        # 上界 2*长度+20 是经验值: 这里只需要区分"还能活动"和"快被自己围死", 数满 cap 就收工,
        # 把最坏 O(棋盘面积) 的 BFS 压到 O(蛇长), 于是它敢被放进每步的塑形项里。
        # 注意返回的是"被截断过的可达格数": 用来做差 (走前 vs 走后) 有效, 当绝对空间量用会失真。
        cap = 2 * len(self.body) + 20  # 只要判断"空间是否紧张", 够用就提前收工
        seen = {cell}
        stack = [cell]
        n = self.size
        while stack and len(seen) < cap:
            cx, cy = stack.pop()
            for dx, dy in DIRS:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < n and 0 <= ny < n):
                    continue
                p = (nx, ny)
                if p in seen or p in blocked:
                    continue
                seen.add(p)
                stack.append(p)
        return len(seen)

    # 曼哈顿距离: 本环境没有斜走, 它正好是两点之间的最少步数, 可以直接当势函数用。
    # cell 为 None (该种果子当前不存在) 时返回 None, 让调用方自己跳过塑形,
    # 而不是塞一个魔法值进来 (那样会悄悄把"没有果子"当成"果子就在脚下")。
    # trainer 可以把"贪婪评估最好成绩"同步进来, 让达标奖励的门槛对齐真实水平,
    # 而不是只看训练期含探索的分数 (探索期的局更短, 会低估水平)
    def set_history_best(self, value: float) -> None:
        self.history_best = max(0, int(value))

    # 进度 0~1: 得分相对 score_ref 的比例 (封顶 1)
    def _progress(self) -> float:
        return min(1.0, self.score / self.score_ref)

    def _reward_scale(self) -> float:
        return 1.0 + self.score_reward_gain * self._progress()

    def _penalty_scale(self) -> float:
        # 下限 0.05: 惩罚不能缩到 0, 否则高分局可以零成本自杀
        return max(0.05, 1.0 - self.score_penalty_shrink * self._progress())

    def _dist(self, x: int, y: int, cell: tuple[int, int] | None) -> int | None:
        if cell is None:
            return None
        return abs(x - cell[0]) + abs(y - cell[1])

    # ---------------------------------------------------------------- gym-ish
    def reset(self, seed: int | None = None) -> np.ndarray:
        # 给了 seed 就重建 rng: 让"同一 seed 复现同一局"成立, 但会打断 __init__ 里传进来的那条随机流
        # (评估/录像用; 训练时一般传 None, 保持与经验回放不相关的连续随机性)。
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # 出生点固定在棋盘中心, 头朝右, 身体向 -x 方向排开。
        # init_len 超过 cx+1 时身体会伸出左边界, 那是非法配置 (调用方自担), 这里故意不做回绕/夹取。
        cx, cy = self.size // 2, self.size // 2
        self.body = [(cx - i, cy) for i in range(self.init_len)]  # 头在前, 身体向左延伸
        self.dir = RIGHT
        self.food = None
        self.poison = None
        self.steps = 0
        self.steps_since_food = 0
        self.score = 0
        self.max_len = len(self.body)
        self.food = self._spawn_cell()
        self._maybe_spawn_poison()
        return self._obs()

    def _obs(self) -> np.ndarray:
        if self.obs_mode == "grid":
            return self._obs_grid()
        if self.obs_mode == "flat":
            return self._obs_flat()
        hx, hy = self.body[0]
        body = set(self.body)
        n = self.size

        def danger(x: int, y: int) -> float:
            if not (0 <= x < n and 0 <= y < n):
                return 1.0
            return 1.0 if (x, y) in body else 0.0

        # 相对方向: (直, 右, 左)。DIRS 顺时针排列, 所以 +1 是右转、-1 是左转, mod 4 负责回绕。
        # 这个三元组的顺序就是观测 0..5 位的顺序 (每 3 位一组), 改它等于改特征含义。
        rel = (self.dir, (self.dir + 1) % 4, (self.dir - 1) % 4)  # 直 右 左
        out = [0.0] * (OBS_DIM + 4 if self.obs_mode == "vector_poison" else OBS_DIM)
        k = 0
        for dist in (1, 2):
            for d in rel:
                dx, dy = DIRS[d]
                out[k] = danger(hx + dx * dist, hy + dy * dist)
                k += 1
        # 朝向 one-hot 落在 6..9 位: 偏移量 6 是"6 个危险位"的结果, dir 本身就是 0..3。
        out[6 + self.dir] = 1.0
        # 果子不存在时退化成头所在格, 于是 10..13 全 0: 策略看到的是"没有果子信号",
        # 而不是一个假的"正前方有果子" (后者会让 value 学到一个根本不存在的状态)。
        fx, fy = self.food if self.food is not None else (hx, hy)
        out[10] = 1.0 if fy < hy else 0.0
        out[11] = 1.0 if fy > hy else 0.0
        out[12] = 1.0 if fx < hx else 0.0
        out[13] = 1.0 if fx > hx else 0.0
        # 可选的第 15~18 位: 毒果相对方向 (上/下/左/右, 无毒果时全 0)。
        # 与果子那 4 位同一套写法, 便于网络共用特征; 毒果消失时全 0 = "没有威胁", 不是"就在原地"。
        if len(out) > OBS_DIM:
            if self.poison is not None:
                px, py = self.poison
                out[14] = 1.0 if py < hy else 0.0
                out[15] = 1.0 if py > hy else 0.0
                out[16] = 1.0 if px < hx else 0.0
                out[17] = 1.0 if px > hx else 0.0
        return np.asarray(out, dtype=np.float32)

    def _obs_flat(self) -> np.ndarray:
        """256 维整盘观测: 0 空 / +0.5 蛇身 / +1.0 蛇头 / -1.0 果子 / -0.5 毒果。"""
        n = self.size
        out = np.zeros(n * n, dtype=np.float32)
        for x, y in self.body:
            out[y * n + x] = 0.5
        hx, hy = self.body[0]
        out[hy * n + hx] = 1.0
        if self.food is not None:
            out[self.food[1] * n + self.food[0]] = -1.0
        if self.poison is not None:
            out[self.poison[1] * n + self.poison[0]] = -0.5
        return out

    def _obs_grid(self) -> np.ndarray:
        """4 通道网格: 0=蛇身, 1=蛇头, 2=果子, 3=毒果。供卷积网络使用。"""
        n = self.size
        grid = np.zeros((4, n, n), dtype=np.float32)
        # 索引顺序是 grid[通道, y, x]: 行优先存放, 与坐标 (x, y) 的字母顺序正好相反。
        for x, y in self.body:
            grid[0, y, x] = 1.0
        hx, hy = self.body[0]
        grid[1, hy, hx] = 1.0
        if self.food is not None:
            grid[2, self.food[1], self.food[0]] = 1.0
        if self.poison is not None:
            grid[3, self.poison[1], self.poison[0]] = 1.0
        return grid

    def step(self, action: int):
        action = int(action)
        # 反向动作"被忽略"而不是"判死": 掉头在物理上等于咬自己脖子, 但把它算成死亡有两个坏处 ——
        # 1) 探索期的随机策略会为了一个毫无信息量的按键死掉, 一条 3.0 的死亡样本把这次 rollout 里
        #    其他合法动作的信用分配全盖住了; 2) 玩家手滑按反键就输, 人机交互上很难受。
        # 所以这里把该帧退化成"沿原方向继续走", 代价只是浪费一步。allow_reverse=True 留给消融实验。
        if not self.allow_reverse and action == (self.dir + 2) % 4:
            action = self.dir  # 反向键被忽略
        # 忽略分支里 action 已经被改回 self.dir, 所以这一句对所有情况都成立, 不需要再分支。
        self.dir = action
        dx, dy = DIRS[self.dir]
        hx, hy = self.body[0]
        nx, ny = hx + dx, hy + dy
        self.steps += 1
        self.steps_since_food += 1

        # 移动前先拍快照: 距离/空间塑形都靠"走之前 vs 走之后"的差, 必须在改 body 之前算完。
        prev_food_d = self._dist(hx, hy, self.food)
        prev_poison_d = self._dist(hx, hy, self.poison)
        prev_area = self._area((hx, hy)) if self.shape_space else 0

        # info 是给外层日志/评估用的结构化结果; 先填"活着且未截断"的默认值, 各出口再覆写。
        info = {"score": self.score, "length": len(self.body), "truncated": False, "death": None, "ate": None}

        # 先判墙: 界外的格子根本不存在, 判过之后下面的身体检查才敢直接用 (nx, ny) 去查。
        if not (0 <= nx < self.size and 0 <= ny < self.size):
            return self._dead(info, "wall")

        eats_food = self.food is not None and (nx, ny) == self.food
        eats_poison = self.poison is not None and (nx, ny) == self.poison

        # 不吃果子时尾巴会挪走, 所以尾巴当前格子不算撞身体
        # 尾巴当前格子不算撞身体: 没吃到东西时身体整体前移一格, 尾巴会腾出它现在占的格子,
        # 头正好走进去是合法的 (经典贪吃蛇规则, 也是"贴着尾巴绕圈"这个常用技巧的来源)。
        # 吃到东西时身体不缩, 尾巴留在原地, 才必须把尾巴也算成障碍; len(body)==1 时退化成空集。
        if eats_food:
            occupied = set(self.body)
        else:
            occupied = set(self.body[:-1]) if len(self.body) > 1 else set()
        # 撞自己 = 死亡, 与撞墙共用一个出口 (_dead), 只是 reason 不同, 便于统计死因分布。
        if (nx, ny) in occupied:
            return self._dead(info, "self")

        length_before = len(self.body)
        self.body.insert(0, (nx, ny))
        # 奖励从 0 起步逐项累加; step_penalty 默认 0, 调正数等于逼策略尽快吃到东西 (会牺牲安全性)。
        reward = self.step_penalty
        # 缩放系数按"本步开始时的得分"算, 一旦定下整步复用 ——
        # 否则吃到果子的那一步会因为 score 已 +1 而给自己加价, 第一步果子就成了 5.1 而不是 5。
        gain = self._reward_scale()

        # 毒果: 长度 -3 (与文档里的规格一致), 缩完低于 min_len 直接死。
        # 注意"缩完仍存活"才给 reward_poison (-0.5); 缩死走 _dead, 只给 -3, 不会两个都拿 ——
        # 否则"吃毒果自杀"会变成 -3.5 而不是 -3, 惩罚量级随实现漂移。
        # 这里先把身体裁到 new_len 再返回, 是为了让渲染/日志看到缩完的遗体而不是原长度。
        if eats_poison:
            self.poison = None
            new_len = length_before - 3
            info["ate"] = "poison"
            if new_len < self.min_len:
                if new_len > 0:
                    self.body = self.body[:new_len]
                return self._dead(info, "poison_shrink")
            self.body = self.body[:new_len]
            reward += self.reward_poison * self._penalty_scale()
        # 普通果子: 分数 +1, 超时计数清零, 身体不 pop 于是长度 +1; 再补一个新果子 (可能附带一个毒果)。
        # 这里只给 reward_food (+8)。同一步稍后还会因为长度变大触发 reward_record (+8),
        # 两项相加 = +16, 这就是"一次成长"的实际回报 —— 改其中一项时记得它们是一起生效的。
        elif eats_food:
            self.score += 1
            self.steps_since_food = 0
            food_gain = self.reward_food
            if self.food_scale_len:
                food_gain *= 1.0 + self.food_scale_len * (len(self.body) / self.cells)
            reward += food_gain * gain
            info["ate"] = "food"
            self.food = self._spawn_cell()
            self._maybe_spawn_poison()
        else:
            # 没吃到东西: 头已经插进去了, 弹掉尾巴 = 长度不变, 整条身体前移一格。
            self.body.pop()

        # 距离塑形: 只奖励靠近 (远离给 0), 按用户规格。
        # 单位是"每格": 单轴走一步, 曼哈顿距离 delta 只可能是 -1/0/+1, 因此乘 delta 等价于乘正负号;
        # 若以后把动作改成对角移动 (delta 可达 2), 乘 delta 才仍然正确 —— 别写成常数。
        # 三个跳过条件缺一不可:
        #   info["ate"] != "food"  -> 吃果子那步 food 已重生, prev_food_d 指向消失的旧果子, 差值无意义
        #   self.food is not None  -> 棋盘满 (通关) 时没有果子, 距离未定义
        #   prev_food_d is not None -> 上一步没有果子时也没得比
        # 距离塑形只奖励"靠近"(delta > 0), 远离给 0 而不是给负, 原因有两个:
        #   1) 它等价于势函数塑形 phi = -dist, 理论上不改变最优策略, 只重排中间步骤的回报;
        #   2) 若远离也罚, "原地不动"反而更划算 (任何移动都可能远离), 与本环境"活着优先"的基调冲突。
        # 吃到果子那一帧跳过: prev_food_d 指向的是刚消失的那个果子, 差值没有意义。
        # delta 只可能是 -1/0/+1 (单轴走一步), 所以乘 delta 而不是常数。
        if info["ate"] != "food" and self.food is not None and prev_food_d is not None:
            delta = prev_food_d - self._dist(nx, ny, self.food)
            if self.shape_symmetric:
                reward += self.shape_food * delta * gain   # 靠近 +, 远离 -
            elif delta > 0:
                reward += self.shape_food * delta * gain
        # 毒果塑形同理, 但系数是负的: 只惩罚"靠近毒果", 远离给 0。
        # 系数只有 -0.1: 毒果位置**不在 14 维观测里**, 罚太重等于要求策略对一个看不见的东西
        # 负责, 梯度会变成噪声; 靠近只是"轻提醒", 真正的约束靠本体惩罚 (-3, 与撞墙同级)。
        # 这样策略不会被"必须远离毒果"的持续压力逼进墙角, 可一旦往毒果方向凑就立刻吃亏。
        # 绝对距离奖励: 只要离果子近, 每步都给一点点 (与"靠近"的差分奖励独立)
        # 只在没吃到果子的那步给: 吃到时 distance 已无意义 (果子重生了), 而且吃本身已经给了大额奖励。
        # 刷分风险: 贴着果子绕圈不吃的确能持续拿分 —— 但环境的"无进食耐心"会把这种局截断成 done,
        # 而且 proximity_food 建议不超过 0.05 (一步 ≈ 一颗果子的 1%), 否则策略会选择"靠近但不吃"。
        if self.proximity_food and info["ate"] != "food" and self.food is not None:
            d_now = self._dist(nx, ny, self.food)
            if d_now is not None:
                # max(0, ...): 理论上 d 不会超过 max_dist, 但钳一下保证这一项永远不为负
                reward += self.proximity_food * max(0.0, 1.0 - d_now / self.max_dist) * gain
        if info["ate"] != "poison" and self.poison is not None and prev_poison_d is not None:
            delta = prev_poison_d - self._dist(nx, ny, self.poison)
            if self.shape_symmetric:
                reward += self.shape_poison * delta
            elif delta > 0:
                reward += self.shape_poison * delta

        # 空间塑形: 走完这步后还能自由活动的格子变少就罚 (BFS 基线靠的就是这个信号)
        # 空间塑形默认关闭 (shape_space=0)。打开后能把"越走越窄"和"越走越开阔"区分开,
        # 是唯一一个能提前警告"自围死"的信号; 代价是每步两次 BFS (走前基线 + 走后), 是这里最贵的奖励项。
        # 为什么默认关: 它给的是"全局可达空间", 而 14 维观测里没有任何东西能与它对应,
        # 策略无法把这份奖励归因到具体动作上; 实测 (k=0.02/0.08, 20 万步) 反而比不加略差。
        # 想动它先改观测 (局部视野), 单加奖励项不解决问题。
        if self.shape_space:
            reward += self.shape_space * (self._area((nx, ny)) - prev_area)

        # 长度突破本局纪录
        # max_len 单调增, 所以同一局里只会在真的变长那一刻触发一次。
        # 用"本局纪录"而不是"历史最好成绩": 后者几局之后就再也触发不了, 这条奖励会变成死信号;
        # 也不能用"长度比上一步大", 因为毒果缩身后再慢慢长回来会让同一段长度被反复计费。
        # 于是"毒果缩身 -> 重新长回旧纪录"这段路只有 +8/果子, 没有 +8 —— 这也是对吃毒果的隐性惩罚。
        if len(self.body) > self.max_len:
            self.max_len = len(self.body)
            reward += self.reward_record * gain

        info["length"] = len(self.body)
        info["score"] = self.score
        # 统一缩放: 放在所有奖励项算完之后、任何 return 之前, 保证三处出口口径一致。
        # 只改尺度不改比例, 最优策略不变; 目的只是把价值拉回 Huber δ 合适的量级。
        if self.reward_scale != 1.0:
            reward *= self.reward_scale

        # 果子抽不出来 (空格已被蛇身占满) = 通关: 用 death="win" 标记, 因为它确实"结束了",
        # 而不是把棋盘尺寸不够这种环境 bug 伪装成一次超时截断。
        if self.food is None:  # 整块棋盘填满 = 通关
            info["death"] = "win"
            self._note_score()
            return self._obs(), reward, True, info

        # 超时截断 (truncated) 与死亡 (death) 都返回 done=True, 但语义不同, 外层必须分开处理:
        #   death     = 动作导致了不可逆的失败, 没有未来, bootstrap 目标只能是 0;
        #   truncated = 这局拖太久, 环境主动收尾, 游戏本身还能继续, 必须用 Q(s') 续上,
        #               否则等于把"还活着"的好状态教成负价值。
        # 阈值随长度增长 (patience + 5*length): 蛇越长, 绕一圈找果子本来就该花更多步。
        limit = self.patience + 5 * len(self.body)
        if self.steps_since_food > limit:
            info["truncated"] = True
            self._note_score()
            return self._obs(), reward, True, info

        return self._obs(), reward, False, info

    # 所有死亡原因的公共出口: 只改 info, 奖励统一给 reward_death。
    # 所有失败终局都从这里出: reason 只有四种 —— "wall"(撞墙) / "self"(撞自己) / "poison_shrink"(毒果缩死)。
    # "win"(棋盘填满) 不走这里, 它不是失败: 那条路径返回的是本步正常的果子+纪录奖励, 只是 done=True。
    #
    # 返回 reward_death 时会丢掉本步已经累加的距离塑形 —— 这是有意的, 三个理由:
    #   1) 死亡是终局, 塑形项描述的"未来接近果子"已经不存在了, 留着没有意义;
    #   2) 让 -3 成为一个跨死因可比的常数: 想调"敢不敢冒险"只改 reward_death 一个数,
    #      不会因为"死在本局第几步"而让惩罚量级随机漂移;
    #   3) 若把塑形叠上去, 死亡惩罚会依赖死前那一步距果子的远近, 造成同一种死法奖励不同,
    #      策略会学到"在远处死更划算"这种与意图相反的偏好。
    def _dead(self, info, reason: str):
        # 撞自己 vs 撞墙/毒果缩死用不同的基准惩罚
        base = self.reward_death_self if reason == "self" else self.reward_death
        # 得分越高惩罚越轻 (progress 越大, 系数越小)
        base *= self._penalty_scale()
        if self.death_scale_len:
            # len 越接近初始长度 -> 空格越多 -> 倍数越大; 长到快满盘时倍数回到 1
            room = max(0.0, (self.cells - len(self.body)) / max(1.0, self.cells - self.init_len))
            base *= 1.0 + self.death_scale_len * room
        bonus = self._best_bonus()
        self._note_score()
        info = dict(info)
        info["death"] = reason
        info["truncated"] = False
        info["length"] = len(self.body)
        info["bonus_best"] = bonus
        # 死亡是独立出口 (不经过 step() 末尾那段统一缩放), 这里也要乘同一个系数,
        # 否则 reward_scale=0.1 时"果子 0.8 / 死亡 -3.0" 会把惩罚放大 10 倍, 策略直接变保守。
        total = (base + bonus) * self.reward_scale
        return self._obs(), total, True, info

    # 达标奖励: 只在"死得够好"时给, 截断/通关不给 —— 那两种结束本来就不带失败惩罚。
    # 注意顺序: 必须用**本局结束前**的 history_best 做阈值, 否则一旦本局刷新纪录,
    # 阈值就退化成 0.85×本局成绩, 永远达标, 奖励变成无条件的。
    def _best_bonus(self) -> float:
        if self.history_best <= 0:
            return 0.0
        if self.score < self.bonus_best_ratio * self.history_best:
            return 0.0
        # 已知副作用: 奖励随 history_best 线性增长, 理论上存在"达到阈值就故意送死"
        # 的退化风险。当前量级 (best=41 -> +6.15) 远小于继续成长 (每个果子 +16), 所以不至于;
        # 若以后 best 涨到 200 以上, 建议改成按超越阈值的比例给, 或给这个 bonus 设上限。
        return self.history_best * self.bonus_best_gain

    # 每局结束 (含截断/通关) 都要更新历史最高, 否则只统计"死掉的那局"
    def _note_score(self) -> None:
        if self.score > self.history_best:
            self.history_best = self.score

    # ---------------------------------------------------------------- misc
    # ASCII 渲染: 外层 y 行, 内层 x 列 —— 与网格观测同序, 所以屏幕上就是玩家看到的上下左右。
    # 绘制有先后: 先蛇身/蛇头, 再果子, 最后毒果, 后者覆盖前者, 于是重合格子显示成果子/毒果。
    def render_ascii(self) -> str:
        body = set(self.body)
        # 加边框不是装饰: 16x16 几乎全是空格, 没有边框根本看不出边界在哪, 调走位会很痛苦。
        lines = ["+" + "-" * self.size + "+"]
        for y in range(self.size):
            row = "|"
            for x in range(self.size):
                c = " "
                if (x, y) == self.body[0]:
                    c = "H"
                elif (x, y) in body:
                    c = "o"
                if (x, y) == self.food:
                    c = "*"
                if self.poison is not None and (x, y) == self.poison:
                    c = "X"
                row += c
            lines.append(row + "|")
        lines.append("+" + "-" * self.size + "+")
        return "\n".join(lines)
