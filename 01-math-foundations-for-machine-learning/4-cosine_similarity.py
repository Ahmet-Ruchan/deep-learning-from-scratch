# Pure Python implementation of cosine similarity
import math

def cosine_similarity_py(vector1, vector2):
    
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must be of the same length")
    else:
        dot = 0
        for x, y in zip(vector1, vector2):
            dot += x * y
        
        norm_v1 = 0
        norm_v2 = 0
        
        for x in vector1:
            norm_v1 += x ** 2

        for x in vector2:
            norm_v2 += x ** 2

        norm_v1 = math.sqrt(norm_v1)
        norm_v2 = math.sqrt(norm_v2)
        
        if norm_v1 == 0 or norm_v2 == 0:
            raise ValueError("Cosine similarity is undefined for zero vectors")

        return float(dot / (norm_v1 * norm_v2))

# Numpy implementation of cosine similarity
import numpy as np

def cosine_similarity_np(v1, v2):
    # Guard clauses: reject invalid input early
    if len(v1) != len(v2):
        raise ValueError("Vectors must be of the same length")

    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    return float(np.dot(v1, v2) / (norm_v1 * norm_v2))
    
# Test the implementations
vector1 = [1, 2, 3, 4, 5]
vector2 = [6, 7, 8, 9, 10]

print(cosine_similarity_py(vector1, vector2))
print(cosine_similarity_np(vector1, vector2))

