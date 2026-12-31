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

# Test
print(matrix_dot_vector_py([[1, 2], [2, 4]], [1, 2]))     # Expected: [5, 10]
print(matrix_dot_vector_py([[1, 2], [2, 4]], [1, 2, 3]))  # Expected: -1


a = [[1, 2], [2, 4], [6, 7]]
print(len(a)) # 3
print(len(a[0])) # 2
print(a[0]) # [1, 2]