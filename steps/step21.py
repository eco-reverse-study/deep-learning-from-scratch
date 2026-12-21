def as_variable(obj):
    if isinstace(obj, Variable):
        return obj
    return Variable(obj)