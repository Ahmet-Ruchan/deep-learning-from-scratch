# Matrix Scalar Multiplication Pure Python
def matrix_scalar_multiplication_py(matrix, scalar):
    
    result = []
    
    for row in matrix:
        new_row = []
        for element in row:
            new_row.append(element * scalar)
            
        result.append(new_row)
        
    return result

# Numpy
import numpy as np

def matrix_scalar_multiplication_np(matrix, scalar):
    
    return (np.array(matrix) * scalar).tolist()


# Test
import copy

test_cases = [
    # (name, matrix, scalar, expected)
    ("basic example", [[1, 2], [3, 4]], 2, [[2, 4], [6, 8]]),
    ("zero scalar", [[1, 2], [3, 4]], 0, [[0, 0], [0, 0]]),
    ("identity scalar", [[1, 2], [3, 4]], 1, [[1, 2], [3, 4]]),
    ("negative scalar", [[1, -2], [0, 4]], -3, [[-3, 6], [0, -12]]),
    ("float scalar", [[0.1, 0.2]], 3, [[0.3, 0.6]]),
    ("non-square matrix", [[1, 2, 3], [4, 5, 6]], 2, [[2, 4, 6], [8, 10, 12]]),
    ("single element", [[5]], 4, [[20]]),
]

functions = [matrix_scalar_multiplication_py, matrix_scalar_multiplication_np]

for func in functions:
    for name, matrix, scalar, expected in test_cases:
        original = copy.deepcopy(matrix)
        result = func(matrix, scalar)

        # Shape must match first, because allclose can hide shape errors
        assert np.shape(result) == np.shape(expected), f"{func.__name__} | {name}: wrong shape"

        # Compare floats with a tolerance instead of ==
        assert np.allclose(result, expected), f"{func.__name__} | {name}: got {result}"

        # The input must stay unchanged
        assert matrix == original, f"{func.__name__} | {name}: input was modified"

    print(f"{func.__name__}: {len(test_cases)} tests passed")