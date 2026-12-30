# Pure Python
import math 

def compute_norm_py(values, norm_type):
    if norm_type == "l1":
        total = 0.0
        for x in values:
            total += abs(x)
        return total
    elif norm_type == "l2":
        total = 0.0
        for x in values:
            total += x**2
        return math.sqrt(total)
    elif norm_type == "linf":
        return max(abs(x) for x in values)
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")

# NumPy
import numpy as np

def compute_norm_np(values, norm_type):
    values = np.asarray(values)
    if norm_type == "l1":
        return float(np.sum(np.abs(values)))
    elif norm_type == "l2":
        return float(np.sqrt(np.sum(values**2)))
    elif norm_type == "linf":
        return np.max(np.abs(values))
    elif norm_type == "frobenius":
        if len(values.shape) == 2:
            return float(np.sqrt(np.sum(values**2)))
        else:
            raise ValueError(f"Frobenius norm is only defined for 2D arrays, got shape {values.shape}")
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")

v = [3, -4]
A = np.array([[1, 2], [3, 4]])

# Both versions must agree with hand-computed answers
for norm_type, expected in [("l1", 7), ("l2", 5), ("linf", 4)]:
    assert math.isclose(compute_norm_py(v, norm_type), expected)
    assert math.isclose(compute_norm_np(v, norm_type), expected)

assert math.isclose(compute_norm_np(A, "frobenius"), math.sqrt(30))

# Frobenius must reject anything that is not 2D
for bad in [np.array(v), np.ones((2, 2, 2))]:
    try:
        compute_norm_np(bad, "frobenius")
    except ValueError as e:
        print("OK:", e)
    else:
        raise AssertionError("Expected ValueError")

print("All tests passed")