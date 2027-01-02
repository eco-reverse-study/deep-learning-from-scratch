import math
import numpy as np

class Optimizer:
    def __init__(self):
        self.target = None
        self.hooks = []
    def setup(self, target):
        self.target = target
        return self
    def update(self):
        params = [p for p in self.target.params() if p.grad is not None]
        for f in self.hooks:
            f(params)
        for param in params:
            self.update_one(param)

    def update_one(self, param):
        raise NotImplementedError
    def add_hook(self, f):
        self.hooks.append(f)


class SGD(Optimizer):
    def __init__(self, lr =0.01):
        super().__init__()
        self.lr = lr
    def update_one(self, param):
        param.data -= self.lr*param.grad.data

class MomentumSGD(Optimizer):
    def __init__(self, lr=0.01, momentum = 0.9):
        super().__init__()
        self.lr = lr
        self.momentum = momentum
        self.vs = {}
    def update_one(self, param):
        v_key = id(param)
        if v_key not in self.vs:
            self.vs[v_key] = np.zeros_like(param.data)

        v = self.vs[v_key]
        v *= self.momentum
        v -= self.lr * param.grad.data
        param.data += v


class Adam(Optimizer):
    def __init__(self, alpha=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__()
        self.t = 0            # 지금까지 update한 횟수
        self.alpha = alpha    # 기본 학습률
        self.beta1 = beta1    # 기울기 평균(m)을 얼마나 기억할지
        self.beta2 = beta2    # 기울기 제곱 평균(v)을 얼마나 기억할지
        self.eps = eps        # 0으로 나누는 것을 막는 작은 값
        self.ms = {}
        self.vs = {}

    def update(self, *args, **kwargs):
        self.t += 1
        super().update(*args, **kwargs)

    @property
    def lr(self):
        # 초반에 m, v가 0 쪽으로 치우친 것을 보정한 학습률
        fix1 = 1. - math.pow(self.beta1, self.t)
        fix2 = 1. - math.pow(self.beta2, self.t)
        return self.alpha * math.sqrt(fix2) / fix1

    def update_one(self, param):
        key = id(param)
        if key not in self.ms:
            self.ms[key] = np.zeros_like(param.data)
            self.vs[key] = np.zeros_like(param.data)

        m, v = self.ms[key], self.vs[key]
        beta1, beta2, eps = self.beta1, self.beta2, self.eps
        grad = param.grad.data

        m += (1 - beta1) * (grad - m)          # 기울기의 이동 평균 (모멘텀 역할)
        v += (1 - beta2) * (grad * grad - v)   # 기울기 제곱의 이동 평균 (크기 조절 역할)
        param.data -= self.lr * m / (np.sqrt(v) + eps)
