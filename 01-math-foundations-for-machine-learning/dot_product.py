# Pure Python
def dot_product_pure_python(a, b):
    
    if len(a) != len(b):
        raise ValueError("Vectors must be the same length")
    
    total = 0
    for x, y in zip(a, b):
        total += x * y
    return total

# Numpy
import numpy as np 

def dot_product_numpy(a, b):
    return np.dot(a, b)

# Test the functions
a = [1, 2, 3]
b = [4, 5, 6]

print(dot_product_pure_python(a, b))
print(dot_product_numpy(a, b))

