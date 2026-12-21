class Variable:
    def __init__(self,data):
        self.data = data

import numpy as np
x = Variable(np.array([1]))
print(x.data)
x.data = np.array(10)
print(x.data)