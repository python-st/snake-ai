"""纯 NumPy 的小型 MLP: 14 -> 32 -> 40 -> 32 -> 24 -> 4, ReLU, 输出无 softmax。

手写前向 / 反向传播 + Adam 优化器 + 全局梯度范数裁剪。
"""

from __future__ import annotations

import numpy as np


def he_init(rng: np.random.Generator, fan_in: int, fan_out: int, dtype) -> np.ndarray:
    """He 初始化: std = sqrt(2 / fan_in), 配合 ReLU。"""
    # fan_in 是上一层宽度: W 形状 (fan_out, fan_in), 前向是 x @ W.T, 每个输出都是 fan_in 个输入的加权和,
    # 所以方差要按 fan_in 归一 (按 fan_out 归一是常见的手误, 训练照样能跑, 只是初始化尺度偏了)。
    # 为什么是 sqrt(2/fan_in) 而不是 Xavier 的 sqrt(1/fan_in): 输出后面接 ReLU, 负的一半被压成 0,
    # 前向方差每层腰斩一次, 乘 2 正好补回来。换成 tanh/sigmoid 就得回到 Xavier —— 这两者必须配套。
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_out, fan_in)).astype(dtype)


class MLP:
    policy = "mlp"

    def __init__(self, sizes=(14, 32, 40, 32, 24, 4), rng=None, dtype=np.float32):
        self.sizes = tuple(int(s) for s in sizes)
        rng = np.random.default_rng(0) if rng is None else rng
        self.dtype = dtype
        # params 是 [[W, b], ...]: 每层一组, 组内固定"先权重后偏置"。
        # 反向、优化器状态、权重的存/取都靠这个结构按位置对齐, 顺序不能改。
        self.params: list[list[np.ndarray]] = []
        # sizes 含首尾 (输入 14 / 输出 4), 所以权重一共 len(sizes)-1 组。
        # 形状统一取 (out, in) 是为了前向能直接写 h @ W.T, 反向顺手写成 d.T @ hs[i], 全程不做额外转置。
        for i in range(len(self.sizes) - 1):
            W = he_init(rng, self.sizes[i], self.sizes[i + 1], dtype)
            b = np.zeros(self.sizes[i + 1], dtype=dtype)
            self.params.append([W, b])

    @property
    # n_layers 是 params 的长度, 外部 (优化器建 m/v、逐层遍历) 用它; spec 只描述结构不含权重,
    # 用于写进权重文件后重建同一张网。
    def n_layers(self) -> int:
        return len(self.params)

    @property
    def spec(self) -> dict:
        return {"policy": "mlp", "sizes": list(self.sizes)}

    def new_like(self) -> "MLP":
        return MLP(self.sizes, dtype=self.dtype)

    # 手写前向: hs 存每一层的"输入"(hs[0] = x), masks 存每个 ReLU 的开关。
    # 反向只需要这两样东西, 顺手存下来比反向时重算一遍便宜得多。
    def forward(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        # 统一转成网络 dtype: 调用方可能传 float64 数组或 list, 不转的话矩阵乘会把整条链路升格成
        # float64, 慢一倍, 而且回写参数时 dtype 冲突。
        h = np.asarray(x, dtype=self.dtype)
        hs = [h]
        masks = []
        last = self.n_layers - 1
        for i, (W, b) in enumerate(self.params):
            # 用 z += b 而不是 z = z + b: 省掉一次 (B, out) 的临时数组分配, 手写反向时这是热点。
            z = h @ W.T
            z += b
            # 最后一层不接激活: DQN 要的是无界的 Q 值。套上 softmax/sigmoid 会把 Q 挤进固定区间,
            # 和 TD 目标 (r + γ·max Q) 的量纲就对不上, 学出来的东西会一直欠估。
            if i < last:
                m = z > 0.0
                masks.append(m)
                h = z * m
            else:
                h = z  # 输出层: 直接给 Q 值, 不加 softmax
            hs.append(h)
        if cache is not None:
            # cache 由调用方传入, 只在非 None 时写: 评估/推理路径 (纯前向) 不为反向保存任何东西。
            cache["hs"] = hs
            cache["masks"] = masks
        return h

    def backward(self, dout: np.ndarray, cache: dict) -> list[list[np.ndarray]]:
        hs, masks = cache["hs"], cache["masks"]
        grads: list[list[np.ndarray]] = [None] * self.n_layers  # type: ignore[list-item]
        d = dout
        # 从最后一层往前: grads[i] = [dW, db], 其中 dW = d.T @ hs[i] 由 z = h @ W.T 一阶求导直接得到。
        for i in range(self.n_layers - 1, -1, -1):
            W, _b = self.params[i]
            # (B, out).T @ (B, in) = (out, in), 正好是 W 的形状; db 是对 batch 求和 (bias 每个样本都加了一次)。
            grads[i] = [d.T @ hs[i], d.sum(axis=0)]
            # 传到上一层: 先左乘 W (注意是 d @ W 而不是 d @ W.T —— 方向由 z = h @ W.T 决定),
            # 再乘上一层 ReLU 的掩码 masks[i - 1]; 这里的下标差一位是最容易写错的地方。
            # 用 i > 0 而不是 i >= 0: 最后一层没有对应的 mask, 走到 i == 0 说明梯度已经到输入了。
            if i > 0:
                d = (d @ W) * masks[i - 1]
        return grads

    # ------------------------------------------------------------ 训练相关
    # 为什么只对"选中的动作"回传梯度: loss 只用到 Q[s, a_i] 这一列, 其余动作的 Q 压根没出现在损失里,
    # 它们对损失的偏导严格为 0。若图省事让整张 q 都回传 (比如 dq = q - targets), 等于把没被评估过的
    # 动作往一个来路不明的目标值上拽 —— 这是 DQN 里最隐蔽的偏差来源之一, 而且 loss 曲线看起来一切正常。
    # 另外梯度要对 batch 取均值 (loss 用的是 mean), 所以 dq 再除 batch 大小, 否则等效学习率随 batch 变。
    def td_loss_and_grad(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
        huber: float = 1.0,
    ):
        """只对实际选中的动作回传梯度 (其余输出不上梯度), Huber 损失。"""
        cache: dict = {}
        q = self.forward(states, cache)
        idx = (np.arange(len(actions)), actions)
        pred = q[idx]
        err = pred - np.asarray(targets, dtype=self.dtype)
        abs_err = np.abs(err)
        quad = np.minimum(abs_err, huber)
        # Huber 的分段写法: 小误差 0.5*e^2 (梯度随 e 线性), 大误差 huber*(|e| - huber/2) (梯度封顶在 huber)。
        # 用 min 展开成无分支形式, 对 batch 取 mean; 封顶是为了抑制离群的 TD 目标 (刚 bootstrap 时噪声很大)。
        loss = float(np.mean(0.5 * quad ** 2 + huber * (abs_err - quad)))

        # 除被选中的 (i, a_i) 位置外保持 0, 后面的反向就只会更新"实际做过的动作"那一列的权重。
        dq = np.zeros_like(q)
        # Huber 的导数本来要分段, 但乘上外层系数后正好化简成 clip(e, ±huber): |e|<=huber 时是 e,
        # 否则是 ±huber。再除 batch 大小, 与 loss 里的 mean 对齐。
        dq[idx] = np.clip(err, -huber, huber) / len(actions)
        grads = self.backward(dq, cache)
        return loss, grads, float(pred.mean())

    def copy_from(self, other: "MLP") -> None:
        for (Wa, ba), (Wb, bb) in zip(self.params, other.params):
            Wa[...] = Wb
            ba[...] = bb

    def get_weights(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(W.copy(), b.copy()) for W, b in self.params]

    def set_weights(self, weights) -> None:
        for (W, b), (Wn, bn) in zip(self.params, weights):
            W[...] = Wn
            b[...] = bn


# Adam: 逐参数的 m/v 一阶/二阶矩 + 偏差修正 + 全局 L2 范数裁剪。
# 优化器状态全在自己身上 (m / v / t), 参数数组不携带任何训练状态, 所以换网络实现时只要
# params / grads 还是 [[W, b], ...] 这个结构就能直接复用。
class Adam:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, clip_norm=10.0):
        self.lr = float(lr)
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.clip_norm = float(clip_norm)
        # t 是全局 step 计数 (从 0 开始, 每次 step 前 +1), 偏差修正完全依赖它, 别在别处改。
        self.t = 0
        # m/v 与 params 同构, 一次性按形状建好; 之后永远原地更新, 不再重新分配 (局部变量绑定到这两个列表上)。
        self.m = [[np.zeros_like(p) for p in layer] for layer in params]
        self.v = [[np.zeros_like(p) for p in layer] for layer in params]

    def step(self, params, grads) -> float:
        """全局 L2 范数裁剪后做一步 Adam 更新, 返回裁剪前的梯度范数。"""
        # 全局范数 = 把所有层的所有梯度平方和加在一起再开方, 是"整个参数空间"的一个标量。
        # 关键点: 裁剪必须对所有层一起做。逐层各自裁到 clip_norm 会改变合梯度的方向 (等于给范数大的层
        # 额外降权), 而这里要的是"方向不变, 步长有界"。
        sq = 0.0
        for layer in grads:
            for g in layer:
                sq += float(np.sum(g * g))
        norm = float(np.sqrt(sq))
        scale = 1.0
        if self.clip_norm > 0.0 and norm > self.clip_norm:
            # 同一个 scale 作用于所有层, 各层梯度之间的相对比例因而保持不变 (也就是方向不变)。
            # +1e-12 只是防除零的保险 (走到这里已经 norm > clip_norm > 0, 实际用不到, 但别删)。
            scale = self.clip_norm / (norm + 1e-12)

        # 偏差修正有两种等价写法: (a) 更新时用 m/(1-b1^t) 和 v/(1-b2^t); (b) 把修正折进学习率,
        # lr_t = lr * sqrt(1-b2^t) / (1-b1^t), 之后直接 p -= lr_t * m / sqrt(v)。
        # 这里用 (b): 每个参数少一次除法、少两个临时数组, 数值上完全等价 —— 但改写时要连带改两个系数,
        # 只改一半 (比如漏掉 sqrt) 是典型的"能跑但收敛变慢"的错误。
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        lr_t = self.lr * np.sqrt(c2) / c1
        for pi, (p_layer, g_layer) in enumerate(zip(params, grads)):
            for j, (p, g) in enumerate(zip(p_layer, g_layer)):
                # 乘 scale 写到新变量里, 不原地改 grads: 调用方可能还要拿原始梯度做统计/打日志。
                g = g * scale
                m = self.m[pi][j]
                v = self.v[pi][j]
                # 原地更新: m = b1*m + (1-b1)*g 拆成 *= 再 +=, 省一次 (out, in) 大小的分配。
                m *= self.b1
                m += (1.0 - self.b1) * g
                v *= self.b2
                v += (1.0 - self.b2) * (g * g)
                # eps 加在 sqrt(v) 外面 (与论文一致, 加在根号里会让小梯度被过度放大);
                # 最后 astype 回 p.dtype: 不转的话中间结果是 float64, 原地减法会因 dtype 不匹配报错或偷偷升格。
                p -= (lr_t * m / (np.sqrt(v) + self.eps)).astype(p.dtype)
        # 返回裁剪前的范数 (不是裁剪后的): 外层用它监控训练是不是要炸。
        return norm
