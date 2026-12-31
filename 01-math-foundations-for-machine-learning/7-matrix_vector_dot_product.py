# Pure Python

def matrix_dot_vector_py(a, b):
    # Step 1: the number of columns must match the length of b
    if len(a[0]) != len(b):
        return -1
    
    result = []
    
    for row in a:
        total = 0
        for i in range(len(b)):
            total +=  row[i] * b[i]
            
        result.append(total)
        
    return result

# Numpy 
import numpy as np

def matrix_dot_vector_np(a, b):
    a, b = np.array(a), np.array(b)

    # a.shape is (rows, columns)
    if a.shape[1] != b.shape[0]:
        return -1

    # Which operator performs matrix multiplication: * or @ ?
    return (a @ b).tolist()

# Test
test_cases = [
    # (a, b, expected)
    ([[1, 2], [2, 4]], [1, 2], [5, 10]),           # basic example
    ([[1, 0, 2], [3, 1, 1]], [2, 5, 1], [4, 12]),  # non-square matrix
    ([[1, -2], [0, 3]], [-1, 2], [-5, 6]),         # negative numbers
    ([[1, 2, 3], [4, 5, 6]], [1, 2], -1),          # b matches rows, not columns
]

for func in (matrix_dot_vector_py, matrix_dot_vector_np):
    for a, b, expected in test_cases:
        result = func(a, b)
        assert result == expected, f"{func.__name__}({a}, {b}): expected {expected}, got {result}"
    print(f"{func.__name__}: all tests passed")



#print(matrix_dot_vector_py([[1, 2], [2, 4]], [1, 2]))     # Expected: [5, 10]
#print(matrix_dot_vector_py([[1, 2], [2, 4]], [1, 2, 3]))  # Expected: -1


#a = [[1, 2], [2, 4], [6, 7]]
#print(len(a)) # 3
#print(len(a[0])) # 2
#print(a[0]) # [1, 2]