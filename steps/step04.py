import numpy as np


class Variable:
    def __init__(self, data):
        self.data = data


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(y)
        self.input = input
        self.output = output
        return output

    def forward(self, x):
        raise NotImplementedError()

class Square(Function):
    def forward(self, x):
        return x ** 2


class Exp(Function):
    def forward(self, x):
        return np.exp(x)


def numerical_diff(f,x,eps=1e-4): # eps이 1에 가까울 수록 좋노
    x0 = Variable(x.data - eps)
    x1 = Variable(x.data + eps)
    y0 = f(x0)
    y1 = f(x1)
    return (y1.data-y0.data)/(2*eps)

f = Square()
x = Variable(np.array(2.0))
dy = numerical_diff(f, x)
print(dy) # x^2의 미분값

def f(x):
    A = Square()
    B = Exp()
    C = Exp()
    y1 = C(x)
    y2 = B(A(x))
    return Variable(y1.data * y2.data)

x = Variable(np.array(0.5))
dy = numerical_diff(f, x)
print(dy)