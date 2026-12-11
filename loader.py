"""按权重文件里的 spec 重建网络和环境 —— 让 14 维 MLP 与 4x16x16 CNN 共用一套加载逻辑。"""

from __future__ import annotations

import numpy as np

from agent import DQNAgent
from env import OBS_DIM, SnakeEnv


# 读存档里的 spec。两条路径: 新格式自带 policy/obs_shape (CNN 和 MLP 都能重建),
# 老格式只有 sizes (那必然是一维展平输入的 MLP)。
def read_spec(path: str) -> dict:
    d = np.load(path)
    # np.load 返回 NpzFile, `in` 判断的是键存在与否; 用 policy 当分界标志,
    # 因为它是"按策略类型存全字段"之后才有的键, 老 MLP 存档里只有 sizes。
    if "policy" in d:
        spec = {
            "policy": str(d["policy"]),
            "obs_shape": tuple(int(v) for v in d["obs_shape"]),
            # hidden/fc/n_actions 允许缺省, 兜底值必须与 DQNAgent 的默认值一致,
            # 这样那些只写了 policy+obs_shape 的早期存档也还能打开。
            "hidden": tuple(int(v) for v in d["hidden"]) if "hidden" in d else (32, 40, 32, 24),
            "fc": int(d["fc"]) if "fc" in d else 512,
            "c1": int(d["c1"]) if "c1" in d else 16,
            "c2": int(d["c2"]) if "c2" in d else 32,
            "c3": int(d["c3"]) if "c3" in d else 32,
            "gru": int(d["gru"]) if "gru" in d else 256,
            "n_actions": int(d["n_actions"]) if "n_actions" in d else 4,
        }
        return spec
    # 老格式: sizes = (输入维, 隐层..., 动作数), 例如 (14, 32, 40, 32, 24, 4)。
    # 这里把首项当 obs_shape=(sizes[0],) 单维, 是因为老 MLP 只吃展平向量,
    # 存档本来就没有"空间结构"这层信息, 强行猜成多维反而会和权重形状对不上。
    sizes = tuple(int(v) for v in d["sizes"])  # 老格式 (只有 MLP)
    return {"policy": "mlp", "obs_shape": (sizes[0],), "hidden": sizes[1:-1],
            "fc": 512, "n_actions": sizes[-1]}


# 按 spec 造一个空壳 agent (权重还没灌)。结构相关字段全部来自 spec,
# 训练侧超参 (lr/gamma/batch...) 走 **kw —— 所以调用方别在 kw 里重复传上面这些同名键, 会撞成 TypeError。
def make_agent(spec: dict, **kw) -> DQNAgent:
    if spec["policy"] == "cnn_gru":
        # 有状态网络只有 PyTorch 实现, 加载时强制走 torch (没装就会在 DQNAgent 里明确报错)
        kw.setdefault("backend", "torch")
        kw.setdefault("device", "auto")
        kw.setdefault("cnn_gru_hidden", spec.get("gru", 256))
    return DQNAgent(
        obs_shape=spec["obs_shape"],
        n_actions=spec["n_actions"],
        policy=spec["policy"],
        hidden=spec["hidden"],
        cnn_fc=spec["fc"],
        cnn_c1=spec.get("c1", 16),
        cnn_c2=spec.get("c2", 32),
        cnn_c3=spec.get("c3", 32),
        **kw,
    )


# 先按 spec 建网, 再灌权重: 顺序不能反。load 是逐层原地写, 网络结构必须已经匹配。
def load_agent(path: str, **kw) -> DQNAgent:
    spec = read_spec(path)
    ag = make_agent(spec, **kw)
    ag.load(path)
    return ag


# 按存档的观测形状反推环境配置, 目的是让"观测的语义"和训练时一致:
# 形状对上但含义不同 (比如通道顺序反了) 的策略会直接崩, 而且崩得毫无提示。
def make_env(path: str, **env_kw):
    """按权重的观测形状挑环境 (网格 / 14 维 / 旧的 39 维 rich)。"""
    spec = read_spec(path)
    obs_shape = spec["obs_shape"]
    # 3 维 -> CNN 的网格观测 (4, 16, 16); 环境侧的开关名是 obs_mode="grid"
    if len(obs_shape) == 3:
        return SnakeEnv(obs_mode="grid", **env_kw)
    # 一维但不是当前 14 维 -> 可能是更早的 39 维 rich 观测 (env_rich)
    if len(obs_shape) == 1 and obs_shape[0] == 256:
        return SnakeEnv(obs_mode="flat", **env_kw)
    if len(obs_shape) == 1 and obs_shape[0] == OBS_DIM + 4:
        return SnakeEnv(obs_mode="vector_poison", **env_kw)
    if len(obs_shape) == 1 and obs_shape[0] != OBS_DIM:
        # env_rich 不一定跟着一起发布, 所以 import 失败不算错, 落到默认的 14 维环境。
        # 真出现"39 维存档 + 没有 env_rich"时, 返回的 SnakeEnv 观测维与存档不符,
        # 后续 load 会在形状校验处报错 —— 这是有意的: 宁可当场炸掉, 也不带着错形状继续跑。
        try:
            from env_rich import RichSnakeEnv

            if obs_shape[0] == RichSnakeEnv.obs_dim:
                return RichSnakeEnv(**env_kw)
        except Exception:
            pass
    # 默认分支: 当前 14 维向量观测环境 (也是 MLP 策略唯一配套的那个)
    return SnakeEnv(**env_kw)
