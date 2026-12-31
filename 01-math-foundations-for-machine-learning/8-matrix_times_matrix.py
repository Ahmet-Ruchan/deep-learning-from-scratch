import numpy as np


# Pure Python
def matrixmul_py(a: list[list[int | float]],
                 b: list[list[int | float]]) -> list[list[int | float]] | int:
    # Columns of a must match rows of b
    if len(a[0]) != len(b):
        return -1

    result = []

    for row in a:
        new_row = []

        # Go through each column of b
        for i in range(len(b[0])):
            total = 0

            # Dot product of this row and column i
            for j in range(len(b)):
                total += row[j] * b[j][i]

            new_row.append(total)

        result.append(new_row)

    return result


# NumPy
def matrixmul_np(a: list[list[int | float]],
                 b: list[list[int | float]]) -> list[list[int | float]] | int:
    a, b = np.array(a), np.array(b)

    # Columns of a must match rows of b
    if a.shape[1] != b.shape[0]:
        return -1

    return (a @ b).tolist()


# Tests
test_cases = [
    # (a, b, expected)
    ([[1, 2], [2, 4]], [[2, 1], [3, 4]], [[8, 9], [16, 18]]),               # basic example
    ([[1, 0, 2], [3, 1, 1]], [[2, 1], [5, 0], [1, 4]], [[4, 9], [12, 7]]),  # non-square matrices
    ([[1, 2], [3, 4]], [[1, 0], [0, 1]], [[1, 2], [3, 4]]),                 # identity matrix
    ([[1], [2]], [[3, 4]], [[3, 4], [6, 8]]),                               # column times row
    ([[1, 2]], [[3], [4]], [[11]]),                                         # single row in a
    ([[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]], -1),                   # same shape, not aligned
]

for func in (matrixmul_py, matrixmul_np):
    for a, b, expected in test_cases:
        result = func(a, b)
        assert result == expected, f"{func.__name__}({a}, {b}): expected {expected}, got {result}"
    print(f"{func.__name__}: all tests passed")