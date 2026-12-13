"""Double DQN 智能体: 网络可插拔 (MLP / CNN), n 步回报, 目标网络, 经验回放。"""

from __future__ import annotations

from collections import deque

import os

import numpy as np

from cnn import CNN, CNN3

try:  # torch 是可选的: 没装就只用 NumPy 后端
    from torch_net import TorchCNN3, TorchCNNRGU
except Exception:  # pragma: no cover
    TorchCNN3 = None
    TorchCNNRGU = None
from nn import MLP, Adam


# 经验回放池: 定长环形数组, 预先分配好 float32 缓冲。
# 为什么不用 deque 存 tuple: 采样时要按 idx 一次性 fancy-index 出整批, 连续 ndarray 的批量拷贝比逐个
# tuple 现组 batch 快得多, 也不会给每一步都产生一批临时对象去压 GC。
class ReplayBuffer:
    def __init__(self, capacity: int = 50_000, obs_shape=(14,), seed: int = 0, hidden_shape=None):
        # 容量 50k 大致覆盖最近上千局的转移: 够让一批相关经验共存, 又不至于把很久以前的旧策略样本一直留着。
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        # s 和 s2 各存一份全量观测, 不共享引用: 环境若原地复用缓冲区, 存引用会被后续 step 悄悄改写。
        # 代价是内存翻倍 —— grid 观测下 50k * 4*16*16 * 4B ≈ 200MB, 两份约 400MB;
        # 内存吃紧先减 buffer_size, 不要减 batch_size (batch 太小, 梯度噪声会盖过学习信号)。
        self.states = np.zeros((capacity, *self.obs_shape), dtype=np.float32)
        self.next_states = np.zeros((capacity, *self.obs_shape), dtype=np.float32)
        # 动作用 int64 存: 后面要直接当 fancy-index, numpy 的高级索引不接受浮点下标
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        # 这里存的 done 是"自举掩码"而不是"本局结束": 1 = 后续不再自举 (真终止), 0 = 继续自举。
        # 截断局存的是 0, 否则价值函数会以为"绕圈太久 = 世界末日"。
        self.dones = np.zeros(capacity, dtype=np.float32)
        # 自举折扣 γ^k, k = 这条样本跨越的步数 (单步 = γ, n 步 = γ^n)。
        # 少了这一列, n>1 时目标值会一律按 γ^1 打折 -> 目标被系统性高估。
        self.boots = np.ones(capacity, dtype=np.float32)
        # 有状态网络 (GRU) 必须把隐藏状态和样本一起存: 采样时只拿到 s_t 而不知道它的历史,
        # 就等于让网络拿"零状态"去解释一个有记忆的状态 —— TD 目标静默全错。
        self.hidden_shape = tuple(hidden_shape) if hidden_shape else None
        if self.hidden_shape:
            self.hiddens = np.zeros((capacity, *self.hidden_shape), dtype=np.float32)
            self.next_hiddens = np.zeros((capacity, *self.hidden_shape), dtype=np.float32)
        self.size = 0
        # ptr 是写指针, size 是有效样本数: 没写满时 size 线性增长, 写满后 size 恒为 capacity, ptr 绕圈覆盖最老的一条
        self.ptr = 0
        self.rng = np.random.default_rng(seed)

    # 写一条转移。满容量后是覆盖写 (最老的样本让位), 没有重要性评分也没有淘汰策略 ——
    # DQN 用均匀回放, 控制样本年龄靠的是容量本身, 而不是挑样本。
    def push(self, s, a, r, s2, done, boot: float = 1.0, h=None, h2=None) -> None:
        i = self.ptr
        if self.hidden_shape is not None:
            if h is None or h2 is None:
                raise ValueError("有状态回放池需要 h/h2: 缺了隐藏状态, 这条样本的目标就是错的")
            self.hiddens[i] = h
            self.next_hiddens[i] = h2
        self.states[i] = s
        self.next_states[i] = s2
        self.actions[i] = a
        self.rewards[i] = r
        self.dones[i] = done
        self.boots[i] = boot
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    # 有放回地均匀抽 batch 条 (integers 是 with replacement): 同一 batch 内出现重复样本是正常现象,
    # 效果相当于给少数样本多一点权重, 不必去重。
    def sample(self, batch: int):
        idx = self.rng.integers(0, self.size, size=batch)
        out = (self.states[idx], self.actions[idx], self.rewards[idx],
               self.next_states[idx], self.dones[idx], self.boots[idx])
        if self.hidden_shape is not None:
            out += (self.hiddens[idx], self.next_hiddens[idx])
        return out

    def __len__(self) -> int:
        return self.size


# Double DQN 智能体: 可插拔的 online 网络 + 只做前向的 target 网络 + 回放池 + n 步回报。
# 三条随机流分开播: 网络初始化用 seed, 回放采样用 seed+1, 探索用 seed+2。
# 好处是改动其中一处的抽样次数, 不会让另外两处的结果漂移, 实验之间才可比、可复现。
class DQNAgent:
    def __init__(
        self,
        obs_shape=(14,),
        n_actions: int = 4,
        policy: str = "mlp",
        # MLP 隐层: 14 -> 32 -> 40 -> 32 -> 24 -> 4, 合计约 3.9k 个权重。
        # 先投到 32 维、放宽到 40 再收窄, 是让"朝向 one-hot + 危险位"这类稀疏特征先组合成小模式;
        # 地图固定 16x16, 网络再大只会更快记住地图而不是学会策略。
        hidden=(32, 40, 32, 24),
        cnn_fc: int = 256,
        cnn_c1: int = 16,
        cnn_c2: int = 32,
        cnn_c3: int = 32,
        backend: str = "numpy",   # "numpy" | "torch"
        device: str = "auto",     # torch 后端用: auto/cpu/cuda/dml
        lr: float = 3e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_size: int = 50_000,
        # target 硬同步周期, 单位是"梯度步"不是环境步 —— 原因写在 train_step 同步那一段
        target_sync: int = 500,
        # 全局梯度范数裁剪阈值: 3e-4 的 Adam 平时用不到它, 只在早期吃到 +8 纪录奖励那种大误差时兜一下底
        clip_norm: float = 10.0,
        # ε 线性退火: 1.0 (几乎纯随机) 衰减到 eps_end, 分母是 eps_decay 个环境步。
        # 用环境步而不是梯度步, 因为探索预算对应的是"试了多少个动作", 与 --train-every 无关。
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: int = 50_000,
        # Huber 的切换点 δ=1.0: TD 误差在 ±1 内用二次, 之外改线性,
        # 免得早期 +8/-3 这种量级的误差一次就把网络推歪 (纯 MSE 在这里很容易炸)。
        huber: float = 1.0,
        # n 步回报的 n; 1 = 标准 Double DQN。n>1 让奖励更快传播回前面的状态,
        # 但也更容易被局末截断的边界搞脏 (详见 observe 与 _flush_front 的说明)。
        n_step: int = 1,
        cnn_gru_hidden: int = 256,
        threads: int = 0,
        seed: int = 0,
        dtype=np.float32,
    ):
        self.obs_shape = tuple(int(v) for v in obs_shape)
        self.n_actions = int(n_actions)
        self.policy = policy
        self.cnn_gru_hidden = int(cnn_gru_hidden)
        # torch-CPU 的线程数: 实测 4 线程 63ms / 8 线程 56ms (batch 64)。
        # 默认 0 = 不动 torch 的默认值; 传 >0 就设成该值, 别超过物理核数, 否则只会多出调度开销。
        if threads > 0:
            try:
                import torch as _t
                _t.set_num_threads(int(threads))
            except Exception:
                pass
        rng = np.random.default_rng(seed)
        # 两条分支只在"观测怎么进网络"上不同: cnn 直接吃 (4, 16, 16) 的通道优先网格;
        # mlp 先把观测展平成一维, 所以 sizes 首项是 prod(obs_shape) 而不是 obs_shape 本身。
        self.backend = backend
        if policy == "cnn_gru":
            # CNN 编码器 + GRU: 只有 PyTorch 后端 (手写 NumPy 版没有 RNN 反向传播, 也不打算写)
            if TorchCNNRGU is None:
                raise RuntimeError("cnn_gru 需要 torch: pip install torch")
            if backend != "torch":
                raise ValueError("cnn_gru 只支持 --backend torch")
            self.online = TorchCNNRGU(self.obs_shape, self.n_actions, c1=cnn_c1, c2=cnn_c2,
                                      c3=cnn_c3, fc=cnn_fc, gru=cnn_gru_hidden,
                                      device=device, lr=lr, clip_norm=clip_norm, seed=seed)
            self.hidden = tuple(hidden)
            self.cnn_fc, self.cnn_c1, self.cnn_c2, self.cnn_c3 = (
                int(cnn_fc), int(cnn_c1), int(cnn_c2), int(cnn_c3))
        elif policy == "cnn3":
            # 三层卷积版: conv16 -> conv64 -> pool -> conv32 -> 展平 2048 -> 1024 -> 4
            if backend == "torch":
                if TorchCNN3 is None:
                    raise RuntimeError("需要 torch 才能用 --backend torch")
                self.online = TorchCNN3(self.obs_shape, self.n_actions, c1=cnn_c1, c2=cnn_c2,
                                        c3=cnn_c3, fc=cnn_fc, device=device, lr=lr,
                                        clip_norm=clip_norm, seed=seed)
            else:
                self.online = CNN3(self.obs_shape, self.n_actions, c1=cnn_c1, c2=cnn_c2,
                                   c3=cnn_c3, fc=cnn_fc, rng=rng, dtype=dtype)
            self.hidden = tuple(hidden)
            self.cnn_fc, self.cnn_c1, self.cnn_c2, self.cnn_c3 = (
                int(cnn_fc), int(cnn_c1), int(cnn_c2), int(cnn_c3))
        elif policy == "cnn":
            self.online = CNN(self.obs_shape, self.n_actions, c1=cnn_c1, c2=cnn_c2,
                              fc=cnn_fc, rng=rng, dtype=dtype)
            self.hidden = tuple(hidden)
            self.cnn_fc = int(cnn_fc)
            self.cnn_c1, self.cnn_c2 = int(cnn_c1), int(cnn_c2)
            self.cnn_c3 = int(cnn_c3)
        else:
            self.hidden = tuple(hidden)
            self.cnn_fc = int(cnn_fc)
            self.cnn_c1, self.cnn_c2 = int(cnn_c1), int(cnn_c2)
            self.cnn_c3 = int(cnn_c3)
            sizes = (int(np.prod(self.obs_shape)),) + self.hidden + (self.n_actions,)
            self.online = MLP(sizes, rng=rng, dtype=dtype)
        # target 与 online 同结构、参数独立; 它只做前向、不进优化器, 作用是给 TD 目标一个"冻结一段时间"的参照。
        # 建好后必须立刻对齐一次, 否则开局 TD 目标来自随机网络, 前几百步等于拿噪声当老师。
        self.target = self.online.new_like()
        self.target.copy_from(self.online)

        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_sync = int(target_sync)
        self.huber = float(huber)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay = max(1, int(eps_decay))

        # 优化器拿的是 online.params 里那些数组的引用; 后面 load 用原地赋值写回权重,
        # 所以 Adam 的 m/v 始终和权重是同一块内存, 不会被换掉。
        # torch 后端的网络自己带优化器 (self_optimizing), 不给它套 NumPy 的 Adam
        self.opt = None if getattr(self.online, "self_optimizing", False) else             Adam(self.online.params, lr=lr, clip_norm=clip_norm)
        # 回放池用 seed+1、探索用 seed+2: 三者互不消耗对方的随机数, 续训或改超参时不会互相牵连
        self.recurrent = bool(getattr(self.online, "recurrent", False))
        self.buffer = ReplayBuffer(buffer_size, self.obs_shape, seed=seed + 1,
                                   hidden_shape=getattr(self.online, "hidden_shape", None))
        # 有状态网络当前的隐藏状态 (1, H); 局末清零
        self._h = None
        self._h_used = None
        if self.recurrent:
            self.reset_hidden()
        self.rng = np.random.default_rng(seed + 2)
        self.n_step = max(1, int(n_step))
        # n 步回报的待定窗口: 装着最近还没"结算"的 (s, a, r, s2, done), 凑够 n 条或本局结束时才拼成样本入池
        self._pending: deque = deque()
        # 两个计数器含义不同, 千万别混用:
        #   updates   = 梯度步数 (target 同步按它计, 它衡量网络被改动了多少次)
        #   env_steps = 与环境交互的步数 (ε 退火按它计, 它衡量试了多少个动作)
        # --train-every N 会让 env_steps 约为 updates 的 N 倍。
        self.updates = 0
        self.env_steps = 0

    @property
    # 展平后的层宽度; 只对 mlp 有意义 (cnn 的层形状由 obs_shape 推)。save 时也存一份, 老加载器靠它重建网络
    def sizes(self):
        return (int(np.prod(self.obs_shape)),) + self.hidden + (self.n_actions,)

    @property
    def lr(self) -> float:
        if self.opt is None:
            return float(self.online.opt.param_groups[0]["lr"])
        return self.opt.lr

    # 改学习率: torch 后端改它自己 Adam 的参数组, NumPy 后端改 Adam.lr。
    # 长跑的学习率退火每步都会调它, 所以必须两边都覆盖到。
    def set_lr(self, lr: float) -> None:
        if self.opt is None:
            for g in self.online.opt.param_groups:
                g["lr"] = float(lr)
        else:
            self.opt.lr = float(lr)

    # 线性退火: eps_start + min(1, t/eps_decay) * (eps_end - eps_start)。
    # min(1, ...) 是关键: 退火走完就永久停在 eps_end, 不会继续往下把探索量压成负数。
    # 不传 env_steps 就用内部计数 (续训后是存档恢复的值); train.py 传的是 1-based 循环步, 最多差 1 步, 不影响曲线。
    def epsilon(self, env_steps: int | None = None) -> float:
        t = self.env_steps if env_steps is None else env_steps
        return self.eps_start + min(1.0, t / self.eps_decay) * (self.eps_end - self.eps_start)

    # 单条观测 -> n_actions 个 Q 值; [None, ...] 是在前面补一个 batch 维, 因为网络只接受 [B, ...] 的输入
    # 有状态网络: 一局开始 (或评估每局开始) 必须清空隐藏状态, 否则上一局的记忆会漏进这一局
    def reset_hidden(self) -> None:
        if not getattr(self, "recurrent", False):
            return
        self._h = self.online.zero_hidden(1)
        self._h_used = self._h

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        if getattr(self, "recurrent", False):
            h_in = self._h
            q, h_next = self.online.forward_h(np.asarray(obs)[None, ...], h_in)
            # 记下"算这步 Q 用的隐藏状态": 它是这条转移的 h, 要被存进回放池
            self._h_used, self._h = h_in, h_next
            return q[0]
        return self.online.forward(np.asarray(obs)[None, ...])[0]

    # ε-greedy。epsilon=0.0 (评估) 时就是纯贪婪, 取 argmax(Q) 而不是对 softmax 采样:
    # 要的是"当前最优动作"本身, 不是动作分布的一次抽样 —— 抽样只会让评估分数多一层方差。
    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        if getattr(self, "recurrent", False):
            # 有状态网络不能"探索时跳过前向": 那一步的隐藏状态就不会推进, 之后所有样本的 h 全部错位
            q = self.q_values(obs)
            explore = epsilon > 0.0 and self.rng.random() < epsilon
            return int(self.rng.integers(self.n_actions)) if explore else int(np.argmax(q))
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(obs)))

    # 记一条转移。这里两个"结束"标记必须分开传, 是本文件最容易写错的地方:
    #   done        = 自举掩码: 1 表示 s2 之后真的没有未来了, TD 目标里要砍掉 γ·Q(s2)
    #   episode_end = 本局是否就此结束: 真死亡和超时截断都算
    # train.py 传进来的 done 是 (done and not truncated): 超时截断不是 MDP 终止, s2 还活着, 必须继续自举;
    # 但它确实是本局结束, 所以下面要把 _pending 冲干净。
    # 若二者不区分, 上一局尾巴的 (s, a, r, s2) 会和下一局 reset 后的头几步拼成一条跨局样本:
    # 那条样本的回报把两局奖励加在一起, s2 还是另一局的开局状态 —— 错的样本, 而且会被反复采样进训练。
    def observe(self, s, a, r, s2, done, episode_end=None) -> None:
        # 兼容只传 5 个位置参数的老调用: 此时把 done 同时当成自举掩码和局末标志。
        # 严格说截断局这样会漏清窗口, 新代码应显式传 episode_end。
        ended = bool(done) if episode_end is None else bool(episode_end)
        if self.recurrent:
            h_in, h_out = self._h_used, self._h
        else:
            h_in = h_out = None
        self._pending.append((s, a, r, s2, float(done), h_in, h_out))
        # 局末: 窗口里剩几条就结算几条 (窗口长度逐次递减), 保证最后 n-1 步也能进池。
        # 否则每局末尾的转移永远学不到, 而"撞死之前那一格"恰恰是最该学的负样本。
        if ended:
            while self._pending:
                self._flush_front(len(self._pending))
            # 一局结束: 隐藏状态清零, 否则下一局会带着上一局的记忆 (跨局污染)
            self.reset_hidden()
        # 中局: 窗口满 n 条就结算最老的那条, 用其后 n-1 条的奖励补成 n 步回报
        elif len(self._pending) >= self.n_step:
            self._flush_front(self.n_step)
        self.env_steps += 1

    # 结算窗口最前面那条: 用其后 k-1 条把单步奖励拼成 k 步折扣回报
    #   ret = r0 + γ·r1 + ... + γ^(k-1)·r(k-1), 自举点顺延到第 k 步的 s2
    # last_done 取窗口内最后一条的 done, 这样"窗口中途真的死过"时不会错误地自举到死后的状态。
    # 已知偏差: train_step 里的自举项乘的是 γ 而不是 γ^k, 只有 k=1 时精确;
    # 打开 --n-step > 1 时等于把远端价值又多打了 γ^(k-1) 的折。
    def _flush_front(self, k: int) -> None:
        s0, a0, _r0, _s20, _d0, h0, _h0out = self._pending.popleft()
        ret = 0.0
        last_s2 = _s20
        last_h2 = _h0out
        last_done = 0.0
        for i in range(k):
            if i == 0:
                item = (s0, a0, _r0, _s20, _d0, h0, _h0out)
            else:
                if i - 1 >= len(self._pending):
                    break
                item = self._pending[i - 1]
            ret += (self.gamma ** i) * float(item[2])
            last_s2 = item[3]
            last_done = float(item[4])
            last_h2 = item[6]
        # 目标 = Σ γ^i·r_i + γ^k·Q(s_{t+k}), 所以自举折扣必须按实际累积步数 k 存
        self.buffer.push(s0, a0, ret, last_s2, last_done, boot=float(self.gamma ** k),
                         h=h0, h2=last_h2)

    # 一次梯度更新。返回的 dict 只喂给日志 (loss/grad_norm/mean_q/td_target/synced), 不参与控制流
    def train_step(self):
        # 池子还不满一个 batch 就先不学 (返回 None); 调用方必须能接受 None —— train.py 的日志里就写成空串
        if len(self.buffer) < self.batch_size:
            return None
        batch = self.buffer.sample(self.batch_size)
        s, a, r, s2, done, boot = batch[:6]
        h0 = batch[6] if self.recurrent else None
        h1 = batch[7] if self.recurrent else None
        # Double DQN 的核心: 用 online 选出每个样本的最优动作, 再用 target 给这个动作估值。
        # 普通 DQN 让 target 同时负责"选"和"评", max 带来的正偏差会被 γ 一路累积放大;
        # 把选择和评估拆到两个网络上, 就压掉了这部分系统性高估。
        if self.recurrent:
            # 有状态: 用样本自带的 h' 评估 s2, 否则等于把"有历史的状态"当成"刚开局"来估值
            q_next_online, _ = self.online.forward_h(s2, h1)
            q_next_target, _ = self.target.forward_h(s2, h1)
            a_star = np.argmax(q_next_online, axis=1)
        else:
            q_next_target = self.target.forward(s2)
            a_star = np.argmax(self.online.forward(s2), axis=1)
        q_next = q_next_target[np.arange(len(a_star)), a_star]
        # done 是自举掩码: 真终止时砍掉未来 (y = r); 截断局 done=0, 照样自举, 否则会被误判成世界末日。
        # 折扣用样本自带的 γ^k 而不是恒定 γ: n 步样本的奖励里已经吃掉了中间 k-1 步的折扣,
        # 再乘一次 γ 就等于把 s_{t+k} 当成了 s_{t+1}, 目标被高估。
        y = r + boot * (1.0 - done) * q_next
        if self.opt is None:  # torch 后端: 前向+反向+优化一步到位
            if self.recurrent:
                loss, mean_q, grad_norm = self.online.train_batch(s, a, y, h0, huber=self.huber)
            else:
                loss, mean_q, grad_norm = self.online.train_batch(s, a, y, huber=self.huber)
        else:
            loss, grads, mean_q = self.online.td_loss_and_grad(s, a, y, huber=self.huber)
            grad_norm = self.opt.step(self.online.params, grads)
        # 先 +1 再取模, 于是第 target_sync 次更新之后立刻同步。按梯度步计数而不是环境步, 因为:
        # target 的漂移速度取决于 online 被改动了多少次, 与走了多少步环境无关;
        # --train-every 8 时环境步是更新数的 8 倍, 若按环境步同步, 同步周期就变成 500/8 次更新,
        # 等于把"目标稳定时长"绑到了一个本该纯粹表示吞吐的参数上。
        self.updates += 1
        synced = False
        # 硬同步 (整份拷贝), 不是 Polyak 软更新; target_sync<=0 表示关掉同步 (调试或短跑用)
        if self.target_sync > 0 and self.updates % self.target_sync == 0:
            # 载入后立刻把 target 对齐; 否则续训最初几百步的 TD 目标来自随机初始化的 target, 等于拿噪声当老师
            self.target.copy_from(self.online)
            synced = True
        return {"loss": loss, "grad_norm": grad_norm, "mean_q": mean_q,
                "td_target": float(np.mean(y)), "synced": synced}

    # 存档 = 权重 + 重建结构所需的 spec + 训练进度 + 超参调度。
    # 只存 W/b 是不够的: 加载方必须先知道 policy / obs_shape / 隐层, 才可能建出同形状的网络, 再谈灌权重。
    def save(self, path: str) -> None:
        # 层参数摊平成 W0, W1, ... 再 b0, b1, ... 用层下标做键; 顺序即 params 顺序, load 端逐层对齐
        spec = self.online.spec
        if hasattr(self.online, "save_arrays"):
            # 有状态网络: 整份 state_dict (含 GRU 的 4 组权重) 按 sd:: 前缀存
            payload = dict(self.online.save_arrays())
        else:
            payload = {f"W{i}": W for i, (W, b) in enumerate(self.online.params)}
            payload.update({f"b{i}": b for i, (W, b) in enumerate(self.online.params)})
        # 下面这几个是给 loader.read_spec 用的结构描述: 有 policy+obs_shape 才能区分
        # 14 维 MLP 与 4x16x16 CNN, 否则只能像老格式那样从 sizes 反推。
        payload["policy"] = np.asarray(spec["policy"])
        payload["obs_shape"] = np.asarray(self.obs_shape, dtype=np.int64)
        payload["hidden"] = np.asarray(self.hidden, dtype=np.int64)
        payload["fc"] = np.asarray(self.cnn_fc, dtype=np.int64)
        payload["c1"] = np.asarray(getattr(self, "cnn_c1", 16), dtype=np.int64)
        payload["c2"] = np.asarray(getattr(self, "cnn_c2", 32), dtype=np.int64)
        payload["c3"] = np.asarray(getattr(self, "cnn_c3", 32), dtype=np.int64)
        if getattr(self, "recurrent", False):
            payload["gru"] = np.asarray(int(getattr(self.online, "gru", self.cnn_gru_hidden)),
                                        dtype=np.int64)
        payload["n_actions"] = np.asarray(self.n_actions, dtype=np.int64)
        payload["sizes"] = np.asarray(self.sizes, dtype=np.int64)
        # 训练进度: 续训时 ε 与 target 同步相位从原处接着走, 而不是从头再来
        payload["updates"] = np.asarray(self.updates)
        payload["env_steps"] = np.asarray(self.env_steps)
        # 训练调度也存进去, 否则续训时 epsilon 会跳回高位
        payload["schedule"] = np.asarray(
            [self.lr, self.gamma, self.n_step, self.eps_start, self.eps_end, self.eps_decay],
            dtype=np.float64,
        )
        # 为什么 lr/gamma/n_step 也要一起存: 下一次训练的默认超参未必等于当年那次 run 的,
        # 只恢复权重会让续训悄悄换一套超参 —— ε 从 1.0 重来会把已学策略用随机动作冲掉,
        # 而 γ/n_step 一变, 回报的折扣口径就变了, 存下来的 Q 值尺度直接对不上。
        # 原子写: 直接写目标文件时, 进程在写入中途被杀会留下"半个 zip", 下次 --resume 直接 BadZipFile。
        # 先写同目录临时文件再 os.replace (同盘 rename 是原子的), 于是目标文件要么是旧的完整版, 要么是新的完整版。
        tmp = f"{path}.tmp.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)

    # 从存档恢复: 先校验形状, 再原地写权重, 最后对齐 target 并接上训练进度
    def load(self, path: str, lr_override: float | None = None) -> None:
        data = np.load(path)
        # 老权重没有 obs_shape, 跳过检查 (信任调用方给的 spec); 新权重一律校验,
        # 免得把别的环境训练出来的权重静默灌进一个形状碰巧能广播的网络里。
        saved_shape = tuple(int(v) for v in data["obs_shape"]) if "obs_shape" in data else None
        if saved_shape is not None and saved_shape != self.obs_shape:
            raise ValueError(f"权重观测形状 {saved_shape} 与当前 {self.obs_shape} 不匹配")
        if hasattr(self.online, "load_arrays"):
            self.online.load_arrays(data)
            self.target.copy_from(self.online)
            self.reset_hidden()
            # 递归网络以前在这里直接 return, 把 schedule (lr/gamma/n_step/eps_*) 一起漏掉了 ——
            # 续训 cnn_gru 时 epsilon 全靠"第几步"重新算出来才碰巧没跳回 1.0, gamma/n_step 则被
            # 命令行的默认值悄悄换掉。两条路径现在都走同一个恢复函数。
            self._restore_progress(data, lr_override)
            return
        arrays = [(data[f"W{i}"], data[f"b{i}"]) for i in range(self.online.n_layers)]
        if hasattr(self.online, "load_np"):
            # torch 后端: 整份灌进 state_dict。这些权重文件与 NumPy 版完全通用,
            # 所以在 CPU 上练的模型可以直接拿 GPU 继续练, 反之亦然。
            self.online.load_np(arrays)
        else:
            for i, (Wd, bd) in enumerate(arrays):
                W, b = self.online.params[i]
                if Wd.shape != W.shape:
                    raise ValueError(f"第 {i} 层形状不匹配: 权重 {Wd.shape} vs 网络 {W.shape}")
                # 用 W[...] 原地赋值, 不替换 params 里的引用: Adam 的 m/v 和 target 都还指着这两块内存
                W[...] = Wd
                b[...] = bd
        self.target.copy_from(self.online)
        self._restore_progress(data, lr_override)

    # 恢复"进度 + 调度": env_steps/updates 决定 ε 与 target 同步的相位, schedule 决定 lr/gamma/n_step/ε 曲线
    def _restore_progress(self, data, lr_override: float | None = None) -> None:
        # 进度字段都是"有则恢复": 老存档没有这些键, 保持构造时的 0 即可
        if "env_steps" in data:
            self.env_steps = int(data["env_steps"])
        if "updates" in data:
            self.updates = int(data["updates"])
        # 存档里的 lr 只用于下面那行提示文案; 真正生效的是 opt 的参数组
        saved_lr = None
        if "schedule" in data:
            # 顺序必须与 save 里打包的顺序完全一致: lr, gamma, n_step, eps_start, eps_end, eps_decay
            lr, gamma, n_step, eps_start, eps_end, eps_decay = [float(v) for v in data["schedule"]]
            saved_lr = lr
            if self.opt is None:  # torch 后端: 改它自己 Adam 的参数组
                for g in self.online.opt.param_groups:
                    g["lr"] = lr
            else:
                self.opt.lr = lr
            # 这里不能写 self.lr = lr: lr 是只读 property, 它的值就是从优化器参数组读出来的,
            # 上面改完参数组, self.lr 已经同步了。
            self.gamma = gamma
            self.n_step = max(1, int(n_step))
            self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, max(1, int(eps_decay))
        # 命令行显式给的 lr 优先于存档里的 schedule；否则"续训换学习率"永远做不到
        if lr_override is not None:
            if self.opt is None:
                for g in self.online.opt.param_groups:
                    g["lr"] = float(lr_override)
            else:
                self.opt.lr = float(lr_override)
            # 同上: self.lr 是只读 property, 改优化器就等于改它。原来这里有一行 self.lr = ...,
            # 但 lr 属性没有 setter, 走到这个分支会直接 AttributeError —— 所以"续训换学习率"从未真正跑通。
            print(f"[续训] 学习率按命令行覆盖: {saved_lr if saved_lr else '?'} -> {float(lr_override):g}")
