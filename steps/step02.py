import numpy as np

class Variable:
    def __init__(self,data):
        self.data = data

class Function1:
    def __call__(self, input):
        x= input.data
        f = x**2
        output = Variable(f)
        return output
class Function2:
    def __call__(self, input):
        x = input.data
        f = self.forward(x)
        output = Variable(f)
        return output
    def forward(self,input):
        raise NotImplementedError()
class Square(Function2):
    def forward(self, input):
        return input**2

x=Variable(2)
f = Square()
y=f(x)

print(y.data)