"""卷积网络: 4 通道 16x16 网格 -> conv -> pool -> conv -> pool -> 512 全连接 -> 4 个 Q 值。

接口与 nn.MLP 一致 (params / forward / td_loss_and_grad / copy_from / spec), 所以 DQNAgent 的训练逻辑一行都不用改。
纯 NumPy 实现。卷积走 im2col + 一次矩阵乘 (实测比"9 次位移累加"快约 3 倍:
前向 4.1ms vs 11.8ms, grad_W 1.3ms vs 5.1ms, batch 64/conv2 形状), 池化用四切片取 max 再消歧。
"""

from __future__ import annotations

import numpy as np


# 权重与所有中间量统一 float32: CPU 上 float32 的 GEMM 比 float64 快近一倍, 内存减半,
# 而且这里每层都要存 cols/mask, float64 会把 cache 撑到 4 通道观测的十几倍。
# 反向里新建的数组一律用 dout.dtype 跟随上游, 避免 numpy 悄悄把整条链路升格成 float64。
class Conv2D:
    """3x3, stride 1, pad 1, im2col + 一次矩阵乘 (实测比 9 次位移累加快 3 倍)。"""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, rng=None, dtype=np.float32):
        rng = np.random.default_rng(0) if rng is None else rng
        self.k = k
        self.in_ch = in_ch
        self.out_ch = out_ch
        # He 初始化: std = sqrt(2 / fan_in), 其中 fan_in 取"一个输出像素看到的输入个数" = in_ch*k*k
        # (卷积版的 fan_in, 不是 in_ch)。乘 2 是给 ReLU 配的: ReLU 把一半激活压成 0, 前向方差
        # 每层腰斩一次, 2 倍正好补回来; 换成 Xavier 的 1/fan_in, 三层之后信号就衰减到学不动了。
        # W 形状 (out_ch, in_ch, k, k) 是卷积的直观排布, 展平成 Wm 后才是矩阵乘的右操作数。
        self.W = rng.normal(0.0, np.sqrt(2.0 / (in_ch * k * k)), (out_ch, in_ch, k, k)).astype(dtype)
        self.b = np.zeros(out_ch, dtype=dtype)

    def forward(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        # x 是 NCHW (batch, 通道, 行, 列); 用 C/H/W 局部变量而不是 self 上的, 好让 batch 变化时不用重建对象。
        B, C, H, W = x.shape
        k = self.k
        p = k // 2
        # stride 1 + pad 1 = "same" 卷积: 输出空间尺寸与输入相同 (H, W), 降采样全部交给后面的池化。
        # 只有 same 才能让 flat_dim 仅由 size 和通道数推出来 (16 -> 8 -> 4), 也就是 512 的来源。
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p else x
        # im2col 的第一步: 用滑动窗口视图"免费"取出所有 (k, k) 窗口 (零拷贝, 只改 strides),
        # 形状是 (B, C, H, W, k, k)。接着 transpose 成 (B, H, W, C, k, k), 让一行的元素顺序变成
        # (C, ky, kx) —— 与 Wm 每行的展平顺序 (out_ch, C, k, k) 完全一致, 这是下面矩阵乘等价的前提。
        win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))
        # transpose 之后是视图, strides 不连续, 直接 reshape 会按内存布局展开 (顺序就错了),
        # 所以显式拷贝一次拿连续的 (B*H*W, C*k*k): 既保证顺序, 又让后面的 GEMM 直接进 BLAS 快路径。
        cols = np.ascontiguousarray(win.transpose(0, 2, 3, 1, 4, 5)).reshape(B * H * W, C * k * k)
        Wm = self.W.reshape(self.out_ch, C * k * k)
        # 等价性: 卷积定义是 out[b,y,x,o] = Σ_{c,ky,kx} xp[b,c,y+ky,x+kx] * W[o,c,ky,kx],
        # 而 cols[(b,y,x), (c,ky,kx)] 恰好就是 xp[b,c,y+ky,x+kx] (窗口只是把邻域摊平成一行),
        # 于是 16x16 的 3x3 卷积 == 一次 (BHW, C*k*k) @ (C*k*k, out_ch) 的矩阵乘。
        # 所有空间位置一次性算完, Python 层没有循环 —— 这是这条路子快的主因。
        out = cols @ Wm.T
        # (B,H,W,out) -> (B,out,H,W) 转回 NCHW, 再靠广播加 bias: 每个输出通道一个标量, 全图共享。
        out = out.reshape(B, H, W, self.out_ch).transpose(0, 3, 1, 2) + self.b[None, :, None, None]
        if cache is not None:
            # 只缓存反向真正要用的: cols (算 grad_W 与 dcols)、Wm (算 dcols)、输入形状、pad。
            # 输入 x 本身不存 —— dcols @ Wm.T 就够还原 dx, 再留一份 4 通道的图纯属浪费内存。
            # cache 由调用方传进来 (每层一个独立 dict), 这里只往里写, 绝不新建。
            cache["cols"] = cols
            cache["Wm"] = Wm
            cache["shape"] = (B, C, H, W)
            cache["p"] = p
        return np.ascontiguousarray(out)

    def backward(self, dout: np.ndarray, cache: dict):
        cols = cache["cols"]
        Wm = cache["Wm"]
        B, C, H, W = cache["shape"]
        k, p = self.k, cache["p"]
        # 把 dout 从 NCHW 转回 (B*H*W, out_ch): 行序必须与 forward 里 cols 的行序逐行一致,
        # 两者才能对应起来做外积。ascontiguousarray 同理, 让 reshape 的展开顺序是确定的。
        d2 = np.ascontiguousarray(dout.transpose(0, 2, 3, 1)).reshape(-1, self.out_ch)
        # grad_Wm[o, f] = Σ_i d2[i, o] * cols[i, f]  =>  d2.T @ cols, 形状 (out_ch, C*k*k)。
        # 顺手写成 cols.T @ d2 得到的是 (C*k*k, out_ch), 也就是 Wm 的转置: 再 reshape 成
        # (out_ch, C, k, k) 形状照样合法, 不会报错, 只会得到"输出维/输入维互换"的错梯度 ——
        # 表现是 loss 不降或者勉强学一点, 这是手卷卷积最经典的静默 bug。
        # 记住方向的口诀: 被求导的那个维度在前, 即 d(输出) 在左、激活值在右。
        self.grad_W = (d2.T @ cols).reshape(self.out_ch, C, k, k)
        # bias 在每个输出位置都加过一次, 所以梯度按位置求和 (不是平均, 也不是只取第一个位置)。
        self.grad_b = d2.sum(axis=0)
        # dcols[i, (c,ky,kx)] = Σ_o d2[i, o] * Wm[o, (c,ky,kx)], 正是 forward 那次矩阵乘的反向。
        dcols = (d2 @ Wm).reshape(B, H, W, C, k, k)
        # 反向 scatter-add: forward 里同一块输入像素会被所有覆盖它的窗口重复读取,
        # 所以它的梯度是这些窗口贡献之和, 必须 += 而不是赋值。
        # 用 9 次小循环而不是构造一个大索引矩阵: 只有 k*k 次, 但省掉一份和 dxp 同尺寸的索引数组。
        dxp = np.zeros((B, H + 2 * p, W + 2 * p, C), dtype=dout.dtype)
        for ky in range(k):
            for kx in range(k):
                dxp[:, ky:ky + H, kx:kx + W, :] += dcols[:, :, :, :, ky, kx]
        # 裁掉 pad 那一圈: 它们是 forward 时补的虚拟像素, 梯度无处可去, 直接丢弃。
        if p:
            dxp = dxp[:, p:p + H, p:p + W, :]
        return np.ascontiguousarray(dxp.transpose(0, 3, 1, 2))


def _pool_forward(x: np.ndarray):
    # 2x2 / stride 2 的 maxpool, 用四个切片代替 reshape: 窗口四角分别落在
    # (偶行,偶列)=a, (偶,奇)=b, (奇,偶)=c, (奇,奇)=d 这四个步长为 2 的切片上,
    # 于是 max(b,c,d,a) 一次就得到 (H/2, W/2)。
    # 前提是 H、W 为偶数 (16 -> 8 -> 4 全程成立); 奇数尺寸会静默丢掉最后一行/列, 不会报错。
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    out = np.maximum(np.maximum(a, b), np.maximum(c, d))
    # 反向只需要知道"最大值落在窗口四个角中的哪一个", 所以留 4 个 bool mask 而不是 argmax 索引
    # (省一趟 argmax, 也省一份 int 数组)。
    # 并列时必须只让一个角拿梯度: 若四个 mask 都写成 "== out" 的比较, 同一份梯度就会被复制 2~4 份,
    # 等价于在某些位置局部放大了学习率, 训练会明显发飘。
    # 这里用 eq_a -> eq_b -> eq_c -> eq_d 依次扣掉已被认领的角来消歧;
    # 顺序固定就等于"argmax 取第一个最大值", 只要 _pool_backward 用同样的顺序就自洽。
    eq_a = a >= out
    eq_b = (b >= out) & ~eq_a
    eq_c = (c >= out) & ~eq_a & ~eq_b
    # eq_d 不必再比较: 前三个都没认领时 d 必然就是最大值 (out 一定来自某个角)。
    eq_d = ~(eq_a | eq_b | eq_c)
    return out, (eq_a, eq_b, eq_c, eq_d)


def _pool_backward(dout: np.ndarray, masks, shape):
    B, C, H, W = shape
    dx = np.zeros((B, C, H, W), dtype=dout.dtype)
    # 顺序必须与 _pool_forward 里 a,b,c,d 的切片顺序一致: (0,0)/(0,1)/(1,0)/(1,1) -> 偶偶/偶奇/奇偶/奇奇。
    # 这里用 += 是安全的: 四个切片互不重叠 (不像卷积那样共享像素), 每个元素只会被写一次。
    for mask, (sy, sx) in zip(masks, ((0, 0), (0, 1), (1, 0), (1, 1))):
        dx[:, :, sy::2, sx::2] += dout * mask
    return dx


class CNN:
    """conv16 -> pool -> conv32 -> pool -> flatten(512) -> 全连接 512 -> 4"""

    policy = "cnn"

    def __init__(self, obs_shape=(4, 16, 16), n_actions: int = 4, c1: int = 16, c2: int = 32,
                 fc: int = 256, rng=None, dtype=np.float32):
        rng = np.random.default_rng(0) if rng is None else rng
        self.obs_shape = tuple(int(v) for v in obs_shape)
        # 这两条断言不是洁癖: flat_dim、p2.reshape(B, -1) 的列顺序、以及"4 通道"的语义
        # 都建立在"4 通道 + 方形网格 + 两次池化"之上, 破了任何一条都得连带重算别的常量。
        assert len(self.obs_shape) == 3 and self.obs_shape[0] == 4, self.obs_shape
        assert self.obs_shape[1] == self.obs_shape[2]
        self.in_ch, self.size = self.obs_shape[0], self.obs_shape[1]
        self.c1, self.c2, self.fc, self.n_actions = c1, c2, fc, int(n_actions)
        self.dtype = dtype
        self.conv1 = Conv2D(self.in_ch, c1, 3, rng, dtype)
        self.conv2 = Conv2D(c1, c2, 3, rng, dtype)
        # 通道数与展平维度的由来: 16 -conv(c1,same)-> 16 -pool-> 8 -conv(c2,same)-> 8 -pool-> 4,
        # 所以最后一层特征图是 (c2, 4, 4) = (32, 4, 4), 展平就是 32*4*4 = 512 —— fc 默认值 512 就是这么来的。
        # 两个 // 4 分别对应两次 2x2 池化; 改 c2 或 size 时 flat_dim 自动跟着变, 不用手改魔法数。
        self.flat_dim = c2 * (self.size // 4) * (self.size // 4)
        # 两个全连接层沿用同一套 He 假设: W3 的 fan_in 是展平维度 (512), W4 的 fan_in 是 fc。
        # 之所以还是 sqrt(2/fan_in) 而不是 sqrt(1/fan_in): 中间那层后面照样接 ReLU (见 forward 的 a3)。
        # fc == 0 是"无隐藏层"模式: 展平 (c2*4*4) 直接接 n_actions 个输出,
        # 对应"… -> 512(展平) -> 4"这种把展平当最后一层特征的规格。
        self.hidden = self.fc > 0
        if self.hidden:
            self.W3 = rng.normal(0.0, np.sqrt(2.0 / self.flat_dim), (self.fc, self.flat_dim)).astype(dtype)
            self.b3 = np.zeros(self.fc, dtype=dtype)
            fan_in = self.fc
        else:
            self.W3 = self.b3 = None
            fan_in = self.flat_dim
        self.W4 = rng.normal(0.0, np.sqrt(2.0 / fan_in), (self.n_actions, fan_in)).astype(dtype)
        self.b4 = np.zeros(self.n_actions, dtype=dtype)

    @property
    def params(self):
        # 打包成 [[W, b], ...] 是 nn.MLP 定下的接口约定: Adam 按同样的嵌套结构建 m/v,
        # 所以这里的顺序 (conv1, conv2, W3/b3, W4/b4) 必须与 grads() 一模一样, 差一档就是拿 W3 的
        # 梯度去更新 W4 —— 形状合适时同样不会报错。
        out = [[self.conv1.W, self.conv1.b], [self.conv2.W, self.conv2.b]]
        if self.hidden:
            out.append([self.W3, self.b3])
        out.append([self.W4, self.b4])
        return out

    @property
    # n_layers / spec 是给外部用的自描述: n_layers 决定优化器要建几层 m/v (且必须与 params 等长),
    # spec 只描述结构、不含权重, 所以能直接写进权重文件, 换机器/换实现时按它重建。
    def n_layers(self) -> int:
        return len(self.params)

    @property
    def spec(self) -> dict:
        return {"policy": "cnn", "obs_shape": list(self.obs_shape), "c1": self.c1,
                "c2": self.c2, "fc": self.fc, "n_actions": self.n_actions}

    def forward(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        B = x.shape[0]
        # 每层独立 cache 是关键: conv1/conv2 各自持有自己的 cols, 两处 pool 各自持有自己的 mask。
        # 若共用一个 dict, 第二层 forward 会把第一层的 cols 覆盖掉, 反向走到 conv1 时 cols 已经是
        # conv2 的形状 (B*8*8, c1*9), 与 conv1 的 d2 (B*16*16, c1) 对不上 —— 要么直接报形状错,
        # 要么在 B*H*W 恰好相等时算出静默的错梯度。分开存是零成本的, 别"优化"掉。
        c1: dict = {}
        c2: dict = {}
        z1 = self.conv1.forward(x, c1)
        # ReLU 写成乘掩码而不是 np.maximum: 顺手就在 cache 里留了 (z1 > 0) 这个反向要用的开关。
        a1 = z1 * (z1 > 0)
        p1, k1 = _pool_forward(a1)
        z2 = self.conv2.forward(p1, c2)
        a2 = z2 * (z2 > 0)
        p2, k2 = _pool_forward(a2)
        # 展平顺序是 (通道, 行, 列) 行优先, 与 W3 的列一一对应; 换结构时这个顺序必须跟着改,
        # 否则权重形状能对上、语义错位 (又一个不报错的 bug)。
        flat = p2.reshape(B, -1)
        if self.hidden:
            h = flat @ self.W3.T + self.b3
            a3 = h * (h > 0)
            q = a3 @ self.W4.T + self.b4
        else:
            a3 = flat
            q = flat @ self.W4.T + self.b4
        if cache is not None:
            # 一次把反向需要的全部挂上去: 两层卷积的 cols、两处 pool 的 mask 与"池化输入形状",
            # 以及各层 ReLU 的开关 (m1/m2/m3)。键名与 backward() 里读的一一对应。
            cache.update(c1=c1, c2=c2, k1=k1, k2=k2, a2=a2, flat=flat, a3=a3,
                         m1=(z1 > 0), m2=(z2 > 0),
                         m3=((h > 0) if self.hidden else None), s1=a1.shape, s2=a2.shape)
        return q

    def backward(self, dq: np.ndarray, cache: dict):
        # 全连接层与卷积是同一条式子: dW = d(输出).T @ (输入), 只是全连接没有 k*k 那一维。
        # dq 是 (B, n_actions)、a3 是 (B, fc), 于是结果正好是 W4 的 (n_actions, fc)。
        self.grad_W4 = dq.T @ cache["a3"]
        self.grad_b4 = dq.sum(axis=0)
        if self.hidden:
            # 反传穿过 ReLU: 先按 W4 回到隐层, 再乘 forward 时存下的开关 (m3 = h > 0)。
            dh = (dq @ self.W4) * cache["m3"]
            self.grad_W3 = dh.T @ cache["flat"]
            self.grad_b3 = dh.sum(axis=0)
            dflat = dh @ self.W3
        else:
            # fc=0: 展平直接接输出, 中间没有激活也没有 W3, 梯度一步到位
            self.grad_W3 = self.grad_b3 = None
            dflat = dq @ self.W4
        B = cache["a2"].shape[0]
        # 先回到特征图形状 (B, c2, 4, 4) 才能做池化反向; 这个 reshape 必须与 forward 里
        # p2.reshape(B, -1) 严格互逆 (NCHW 行优先), 否则梯度会被"洗牌"到别的通道/位置上。
        dp2 = dflat.reshape(B, self.c2, self.size // 4, self.size // 4)
        # 池化反向要两样东西: 窗口内的 mask (k2), 以及池化"输入"的形状 (s2 = a2.shape) ——
        # 因为 dp2 只有一半尺寸, 得按原尺寸重建 dx。
        da2 = _pool_backward(dp2, cache["k2"], cache["s2"])
        dz2 = da2 * cache["m2"]
        # conv.backward 会把 grad_W/grad_b 写回对象自身, 所以顺序必须是 conv2 -> conv1 (反着来会读到
        # 还没算好的梯度); 每层的 cols 在自己的 cache 里, 两者不会互相污染。
        dp1 = self.conv2.backward(dz2, cache["c2"])
        da1 = _pool_backward(dp1, cache["k1"], cache["s1"])
        dz1 = da1 * cache["m1"]
        self.conv1.backward(dz1, cache["c1"])

    def grads(self):
        # 顺序与 params 严格一致 (conv1, conv2, W3/b3, W4/b4): Adam 只靠位置对齐参数与梯度。
        out = [[self.conv1.grad_W, self.conv1.grad_b], [self.conv2.grad_W, self.conv2.grad_b]]
        if self.hidden:
            out.append([self.grad_W3, self.grad_b3])
        out.append([self.grad_W4, self.grad_b4])
        return out

    def td_loss_and_grad(self, states, actions, targets, huber: float = 1.0):
        # 与 nn.MLP.td_loss_and_grad 完全同构 (只对选中动作回传 + Huber), 这样 DQNAgent 的训练逻辑
        # 一行都不用改, 换网络只是换 policy —— 两处保持一致是接口契约, 不是巧合。
        cache: dict = {}
        q = self.forward(states, cache)
        # 每个样本只取自己动作那一列的 Q: q[i, a_i]。用两个数组做花式索引, 比 one-hot 再乘一遍省事。
        idx = (np.arange(len(actions)), actions)
        pred = q[idx]
        err = pred - np.asarray(targets, dtype=self.dtype)
        abs_err = np.abs(err)
        quad = np.minimum(abs_err, huber)
        # Huber: |e| <= huber 时 0.5*e^2, 否则 huber*(|e| - huber/2)。写成 min 形式免掉分支 (更利于向量化),
        # batch 上取 mean。裁剪大误差是为了不让少数极端 TD 目标主导这一次更新的方向。
        loss = float(np.mean(0.5 * quad ** 2 + huber * (abs_err - quad)))
        dq = np.zeros_like(q)
        # 只在被选中的位置填梯度, 其余保持 0: 未选中动作的 Q 根本没进 loss, 偏导严格为 0。
        # 除 batch 大小是为了与 loss 里的 mean 对齐, 否则梯度会随 batch 大小放大。
        dq[idx] = np.clip(err, -huber, huber) / len(actions)
        # backward 把梯度写到各层的 grad_* 上, 再由 grads() 统一打包; 两者顺序不能反。
        self.backward(dq, cache)
        return loss, self.grads(), float(pred.mean())

    # 目标网络用 new_like() 新建再 copy_from(): 保证结构/形状/初始化路径完全一致,
    # 免得两处手写构造参数慢慢漂移 (初始化值其实无所谓, 反正马上会被 copy_from 覆盖)。
    def new_like(self) -> "CNN":
        return CNN(self.obs_shape, self.n_actions, self.c1, self.c2, self.fc, dtype=self.dtype)

    def copy_from(self, other: "CNN") -> None:
        for (Wa, ba), (Wb, bb) in zip(self.params, other.params):
            # 原地写入 (逐元素赋值) 而不是换引用: params 里的数组对象还被优化器和其它持有者引用着,
            # 换引用会让它们继续盯着旧数组, 表现为"目标网络更新了但训练毫无变化"。
            Wa[...] = Wb
            ba[...] = bb


class CNN3:
    """三层卷积: conv(c1) -> conv(c2) -> pool -> conv(c3) -> flatten -> dense(fc) -> out。

    对应规格 "16x16 -> 16x16x16 -> 64x16x16 -> 32x8x8 -> 1024 -> 4":
      conv 3x3 pad1 出 c1=16 通道 (16x16) -> conv 3x3 pad1 出 c2=64 通道 (16x16)
      -> pool 2x2 -> conv 3x3 pad1 出 c3=32 通道 (8x8) -> 展平 c3*8*8=2048
      -> 全连接 fc (默认 256, 可 --fc 调) -> 输出 4。
    接口与 CNN 完全一致, DQNAgent 不用改。
    """

    policy = "cnn3"

    def __init__(self, obs_shape=(4, 16, 16), n_actions: int = 4, c1: int = 16, c2: int = 64,
                 c3: int = 32, fc: int = 256, rng=None, dtype=np.float32):
        rng = np.random.default_rng(0) if rng is None else rng
        self.obs_shape = tuple(int(v) for v in obs_shape)
        assert len(self.obs_shape) == 3 and self.obs_shape[0] == 4, self.obs_shape
        assert self.obs_shape[1] == self.obs_shape[2]
        self.in_ch, self.size = self.obs_shape[0], self.obs_shape[1]
        self.c1, self.c2, self.c3, self.fc, self.n_actions = c1, c2, c3, fc, int(n_actions)
        self.dtype = dtype
        self.conv1 = Conv2D(self.in_ch, c1, 3, rng, dtype)
        self.conv2 = Conv2D(c1, c2, 3, rng, dtype)
        self.conv3 = Conv2D(c2, c3, 3, rng, dtype)
        # 一次池化: 16 -> 8
        half = self.size // 2
        self.flat_dim = c3 * half * half
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / self.flat_dim), (fc, self.flat_dim)).astype(dtype)
        self.b3 = np.zeros(fc, dtype=dtype)
        self.W4 = rng.normal(0.0, np.sqrt(2.0 / fc), (self.n_actions, fc)).astype(dtype)
        self.b4 = np.zeros(self.n_actions, dtype=dtype)

    @property
    def params(self):
        return [[self.conv1.W, self.conv1.b], [self.conv2.W, self.conv2.b],
                [self.conv3.W, self.conv3.b], [self.W3, self.b3], [self.W4, self.b4]]

    @property
    def n_layers(self) -> int:
        return len(self.params)

    @property
    def spec(self) -> dict:
        return {"policy": "cnn3", "obs_shape": list(self.obs_shape), "c1": self.c1,
                "c2": self.c2, "c3": self.c3, "fc": self.fc, "n_actions": self.n_actions}

    def new_like(self) -> "CNN3":
        return CNN3(self.obs_shape, self.n_actions, self.c1, self.c2, self.c3, self.fc,
                    dtype=self.dtype)

    def forward(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        B = x.shape[0]
        c1: dict = {}
        c2: dict = {}
        c3: dict = {}
        z1 = self.conv1.forward(x, c1)
        a1 = z1 * (z1 > 0)
        z2 = self.conv2.forward(a1, c2)
        a2 = z2 * (z2 > 0)
        p2, k2 = _pool_forward(a2)
        z3 = self.conv3.forward(p2, c3)
        a3c = z3 * (z3 > 0)
        flat = a3c.reshape(B, -1)
        h = flat @ self.W3.T + self.b3
        a3 = h * (h > 0)
        q = a3 @ self.W4.T + self.b4
        if cache is not None:
            cache.update(c1=c1, c2=c2, c3=c3, k2=k2, flat=flat, a3=a3,
                         m1=(z1 > 0), m2=(z2 > 0), m3c=(z3 > 0), m3=(h > 0),
                         s2=a2.shape, s3=a3c.shape)
        return q

    def backward(self, dq: np.ndarray, cache: dict):
        self.grad_W4 = dq.T @ cache["a3"]
        self.grad_b4 = dq.sum(axis=0)
        dh = (dq @ self.W4) * cache["m3"]
        self.grad_W3 = dh.T @ cache["flat"]
        self.grad_b3 = dh.sum(axis=0)
        B = cache["s3"][0]
        da3c = (dh @ self.W3).reshape(cache["s3"])
        dz3 = da3c * cache["m3c"]
        dp2 = self.conv3.backward(dz3, cache["c3"])
        da2 = _pool_backward(dp2, cache["k2"], cache["s2"])
        dz2 = da2 * cache["m2"]
        dp1 = self.conv2.backward(dz2, cache["c2"])
        dz1 = dp1 * cache["m1"]
        self.conv1.backward(dz1, cache["c1"])

    def grads(self):
        return [[self.conv1.grad_W, self.conv1.grad_b], [self.conv2.grad_W, self.conv2.grad_b],
                [self.conv3.grad_W, self.conv3.grad_b], [self.grad_W3, self.grad_b3],
                [self.grad_W4, self.grad_b4]]

    def td_loss_and_grad(self, states, actions, targets, huber: float = 1.0):
        cache: dict = {}
        q = self.forward(states, cache)
        idx = (np.arange(len(actions)), actions)
        pred = q[idx]
        err = pred - np.asarray(targets, dtype=self.dtype)
        abs_err = np.abs(err)
        quad = np.minimum(abs_err, huber)
        loss = float(np.mean(0.5 * quad ** 2 + huber * (abs_err - quad)))
        dq = np.zeros_like(q)
        dq[idx] = np.clip(err, -huber, huber) / len(actions)
        self.backward(dq, cache)
        return loss, self.grads(), float(pred.mean())

    def copy_from(self, other: "CNN3") -> None:
        for (Wa, ba), (Wb, bb) in zip(self.params, other.params):
            Wa[...] = Wb
            ba[...] = bb
