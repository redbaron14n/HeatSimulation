import numpy as np

npoints = 10
test_matrix = np.zeros((10, 10), dtype=np.float64)
for i in range(1, npoints-1):
    test_matrix[i, i-1] = 1
    test_matrix[i, i] = 2
    test_matrix[i, i+1] = 1
print(test_matrix)