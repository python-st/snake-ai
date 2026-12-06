"""PyTorch 后端: 与 cnn.CNN3 结构完全一致的卷积网络, 可在 CPU / CUDA / DirectML 上跑。

权重与 NumPy 版可以互转 (params_np / load_np 的层顺序与 cnn.CNN3 一致), 所以同一个 .npz
权重文件两边都能读 —— 换设备不需要重训。

设备选择:
  auto  = 有 CUDA 用 CUDA, 有 DirectML(Intel/AMD 核显或独显) 用 DML, 否则 CPU
  cuda / cpu / dml = 强制指定
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover - 没装 torch 时给出可读错误
    HAS_TORCH = False

    class _Missing:
        """占位: 让下面的类定义能通过, 真正用到时再抛可读的错误。"""

        Module = object

        def __getattr__(self, name):
            raise RuntimeError("没有安装 torch, 无法使用 PyTorch 后端 (pip install torch)")

    torch = nn = F = _Missing()


def available_devices() -> list[str]:
    out = ["cpu"]
    if not HAS_TORCH:
        return out
    if torch.cuda.is_available():
        out.append("cuda")
    try:
        import torch_directml  # noqa: F401

        if torch_directml.is_available():
            out.append("dml")
    except Exception:
        pass
    return out


def resolve_device(spec: str = "auto") -> str:
    devs = available_devices()
    if spec == "auto":
        return "cuda" if "cuda" in devs else ("dml" if "dml" in devs else "cpu")
    if spec not in devs:
        raise RuntimeError(f"设备 {spec} 不可用, 本机可用: {devs}")
    return spec


def _to_torch_device(name: str):
    if name == "dml":
        import torch_directml

        return torch_directml.device()
    return torch.device(name)


class _Net(nn.Module):
    """conv -> conv -> pool -> conv -> flatten -> fc -> out (与 NumPy CNN3 同构)。"""

    def __init__(self, obs_shape, n_actions, c1, c2, c3, fc):
        super().__init__()
        ic, size = obs_shape[0], obs_shape[1]
        self.conv1 = nn.Conv2d(ic, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * (size // 2) * (size // 2), fc)
        self.out = nn.Linear(fc, n_actions)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.out(x)


class TorchCNN3:
    """DQNAgent 眼中的"网络对象": 接口与 cnn.CNN3 对齐, 但反向和优化器交给 torch。"""

    policy = "cnn3"
    self_optimizing = True  # 告诉 DQNAgent: 别用 NumPy 的 Adam, 本对象自己更新

    def __init__(self, obs_shape=(4, 16, 16), n_actions: int = 4, c1: int = 16, c2: int = 64,
                 c3: int = 32, fc: int = 1024, device: str = "auto", lr: float = 3e-4,
                 clip_norm: float = 10.0, seed: int = 0):
        if not HAS_TORCH:
            raise RuntimeError("没有安装 torch, 无法使用 PyTorch 后端")
        torch.manual_seed(seed)
        self.obs_shape = tuple(int(v) for v in obs_shape)
        self.n_actions = int(n_actions)
        self.c1, self.c2, self.c3, self.fc = c1, c2, c3, fc
        self.device_name = resolve_device(device)
        self.device = _to_torch_device(self.device_name)
        self.clip_norm = float(clip_norm)
        self.model = _Net(self.obs_shape, self.n_actions, c1, c2, c3, fc).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=float(lr))

    # ---------------------------------------------------------------- 结构
    @property
    def spec(self) -> dict:
        return {"policy": "cnn3", "obs_shape": list(self.obs_shape), "c1": self.c1,
                "c2": self.c2, "c3": self.c3, "fc": self.fc, "n_actions": self.n_actions}

    @property
    def n_layers(self) -> int:
        return 5

    def new_like(self) -> "TorchCNN3":
        return TorchCNN3(self.obs_shape, self.n_actions, self.c1, self.c2, self.c3, self.fc,
                         device=self.device_name, clip_norm=self.clip_norm)

    # ---------------------------------------------------------------- 前向
    def _prep(self, x: np.ndarray):
        t = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
        return t.to(self.device)

    def forward(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        with torch.no_grad():
            q = self.model(self._prep(x))
        return q.detach().cpu().numpy()

    # ---------------------------------------------------------------- 训练
    def train_batch(self, states, actions, targets, huber: float = 1.0):
        """一次梯度更新: Huber(只对选中动作) + 全局范数裁剪; 返回 (loss, mean_q, grad_norm)。"""
        s = self._prep(states)
        a = torch.as_tensor(np.asarray(actions), dtype=torch.long, device=self.device)
        y = torch.as_tensor(np.asarray(targets), dtype=torch.float32, device=self.device)
        q_all = self.model(s)
        pred = q_all.gather(1, a[:, None]).squeeze(1)
        err = pred - y
        abs_err = err.abs()
        quad = torch.clamp(abs_err, max=huber)
        loss = (0.5 * quad ** 2 + huber * (abs_err - quad)).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        # 与 NumPy 版同口径: 先量全局范数, 再裁剪
        total = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total += float((p.grad.detach() ** 2).sum().item())
        grad_norm = total ** 0.5
        if self.clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
        self.opt.step()
        return float(loss.item()), float(pred.mean().item()), float(grad_norm)

    # ---------------------------------------------------------------- 权重互转
    def params_np(self):
        """按 NumPy CNN3 的层顺序导出: conv1.W/b, conv2.W/b, conv3.W/b, W3/b3, W4/b4。"""
        g = {k: v.detach().cpu().numpy() for k, v in self.model.state_dict().items()}
        return [[g["conv1.weight"], g["conv1.bias"]],
                [g["conv2.weight"], g["conv2.bias"]],
                [g["conv3.weight"], g["conv3.bias"]],
                [g["fc1.weight"], g["fc1.bias"]],
                [g["out.weight"], g["out.bias"]]]

    def load_np(self, arrays) -> None:
        cur = self.model.state_dict()
        keys = ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias",
                "conv3.weight", "conv3.bias", "fc1.weight", "fc1.bias", "out.weight", "out.bias"]
        flat = [arr for pair in arrays for arr in pair]
        assert len(flat) == len(keys), (len(flat), len(keys))
        new = {}
        for k, arr in zip(keys, flat):
            if tuple(cur[k].shape) != tuple(arr.shape):
                raise ValueError(f"层 {k} 形状不匹配: 权重 {arr.shape} vs 网络 {tuple(cur[k].shape)}")
            new[k] = torch.as_tensor(np.asarray(arr), dtype=torch.float32)
        self.model.load_state_dict(new)
        self.model.to(self.device)

    def copy_from(self, other: "TorchCNN3") -> None:
        self.model.load_state_dict({k: v.detach().clone() for k, v in other.model.state_dict().items()})
        self.model.to(self.device)

    # 与 NumPy 版同名, 供 agent.save 走同一条路径
    @property
    def params(self):
        return self.params_np()
