# Pure Python implementation of matrix transpose
def transpose_matrix_py(a: list[list[int|float]]) -> list[list[int|float]]:
    """
    Transpose a 2D matrix by swapping rows and columns.
    """
    m = len(a)  # number of rows
    n = len(a[0])  # number of columns

    result = []
    # Each original column becomes a new row
    for j in range(n):
        new_row = []
        # Walk down column j, one row at a time
        for i in range(m):
            new_row.append(a[i][j])
        result.append(new_row)

    return result


# Numpy implementation of matrix transpose
import numpy as np
def transpose_matrix_np(a: np.ndarray) -> np.ndarray:
    """
    Transpose a 2D matrix by swapping rows and columns.
    """
    return a.T

# Non-square input catches swapped dimensions
print(transpose_matrix_py([[1, 2, 3], [4, 5, 6]]))
print(transpose_matrix_np(np.array([[1, 2, 3], [4, 5, 6]])))
# Expected: [[1, 4], [2, 5], [3, 6]]