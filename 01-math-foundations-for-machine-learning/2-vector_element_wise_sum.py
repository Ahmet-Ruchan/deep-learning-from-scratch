# Pure Python
def vector_element_wise_sum_pure_python(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must be the same length")
    
    result = []
    for x, y in zip(a, b):
        result.append(x + y)
    return result 
    #return [x + y for x, y in zip(a, b)]

# Numpy
import numpy as np 

def vector_element_wise_sum_numpy(a, b):
    a ,b = np.array(a), np.array(b)
    
    if a.shape != b.shape:
        raise ValueError("Vectors must be the same shape")
    
    return (a + b).tolist()

# Test
a = [1, 2, 3]
b = [4, 5, 6]

print(vector_element_wise_sum_pure_python(a, b))
print(vector_element_wise_sum_numpy(a, b))