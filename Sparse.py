import numpy as np
from scipy import sparse
import matplotlib.pyplot as plt

print("=" * 70)
print("SCIPY SPARSE MATRIX ANALYSIS")
print("=" * 70)

# 1. CREATE SPARSE MATRICES
print("\n1. CREATING SPARSE MATRICES")
print("-" * 70)

# Create a dense matrix with many zeros
dense_A = np.array([
    [1, 0, 0, 2, 0],
    [0, 0, 3, 0, 0],
    [0, 4, 0, 0, 5],
    [6, 0, 0, 0, 0],
    [0, 0, 7, 0, 8]
])

dense_B = np.array([
    [0, 0, 1, 0, 0],
    [2, 0, 0, 0, 3],
    [0, 0, 0, 4, 0],
    [0, 5, 0, 0, 0],
    [6, 0, 0, 7, 0]
])

print("\nDense Matrix A:")
print(dense_A)
print("\nDense Matrix B:")
print(dense_B)

# Convert to different sparse formats
csr_A = sparse.csr_matrix(dense_A)  # Compressed Sparse Row
csc_A = sparse.csc_matrix(dense_A)  # Compressed Sparse Column
coo_A = sparse.coo_matrix(dense_A)  # Coordinate format
lil_A = sparse.lil_matrix(dense_A)  # List of Lists
dok_A = sparse.dok_matrix(dense_A)  # Dictionary of Keys

csr_B = sparse.csr_matrix(dense_B)

print(f"\nSparsity of A: {1 - csr_A.nnz / (csr_A.shape[0] * csr_A.shape[1]):.2%}")
print(f"Non-zero elements in A: {csr_A.nnz}")

# 2. SPARSE MATRIX FORMATS
print("\n\n2. SPARSE MATRIX FORMATS")
print("-" * 70)

print("\nCSR Format (Compressed Sparse Row) - Best for row operations:")
print(f"  Data: {csr_A.data}")
print(f"  Indices: {csr_A.indices}")
print(f"  Indptr: {csr_A.indptr}")

print("\nCOO Format (Coordinate) - Best for construction:")
print(f"  Row indices: {coo_A.row}")
print(f"  Col indices: {coo_A.col}")
print(f"  Data: {coo_A.data}")

print("\nDOK Format (Dictionary of Keys) - Best for incremental construction:")
print(f"  Dictionary: {dict(dok_A)}")

# 3. CREATING SPARSE MATRICES FROM SCRATCH
print("\n\n3. CREATING SPARSE MATRICES FROM SCRATCH")
print("-" * 70)

# Create using different methods
row = np.array([0, 1, 2, 2, 3])
col = np.array([0, 1, 2, 3, 4])
data = np.array([10, 20, 30, 40, 50])
coo_custom = sparse.coo_matrix((data, (row, col)), shape=(5, 5))
print("\nCustom COO matrix:")
print(coo_custom.toarray())

# Create special sparse matrices
identity = sparse.eye(5)
print("\nSparse Identity matrix (5x5):")
print(identity.toarray())

diag = sparse.diags([1, 2, 3, 4, 5])
print("\nSparse Diagonal matrix:")
print(diag.toarray())

# Random sparse matrix
random_sparse = sparse.random(5, 5, density=0.3, random_state=42)
print("\nRandom sparse matrix (30% density):")
print(random_sparse.toarray())

# 4. BASIC OPERATIONS
print("\n\n4. BASIC OPERATIONS")
print("-" * 70)

# Addition
sum_matrix = csr_A + csr_B
print("\nA + B:")
print(sum_matrix.toarray())

# Subtraction
diff_matrix = csr_A - csr_B
print("\nA - B:")
print(diff_matrix.toarray())

# Scalar multiplication
scaled = csr_A * 2
print("\nA * 2:")
print(scaled.toarray())

# Matrix multiplication
product = csr_A.dot(csr_B)
print("\nA × B:")
print(product.toarray())

# Element-wise multiplication
elementwise = csr_A.multiply(csr_B)
print("\nA ⊙ B (element-wise):")
print(elementwise.toarray())

# 5. MATRIX OPERATIONS
print("\n\n5. MATRIX OPERATIONS")
print("-" * 70)

# Transpose
transpose = csr_A.T
print("\nTranspose of A:")
print(transpose.toarray())

# Power
power = csr_A.power(2)
print("\nA² (element-wise):")
print(power.toarray())

# Sum operations
print(f"\nSum of all elements: {csr_A.sum()}")
print(f"Row sums: {np.array(csr_A.sum(axis=1)).flatten()}")
print(f"Column sums: {np.array(csr_A.sum(axis=0)).flatten()}")

# Mean
print(f"Mean of non-zero elements: {csr_A.data.mean():.2f}")

# 6. INDEXING AND SLICING
print("\n\n6. INDEXING AND SLICING")
print("-" * 70)

print(f"\nElement A[2,1]: {csr_A[2, 1]}")
print(f"Element A[0,0]: {csr_A[0, 0]}")

print("\nRow 2 of A:")
print(csr_A[2, :].toarray())

print("\nColumn 2 of A:")
print(csr_A[:, 2].toarray().flatten())

print("\nSubmatrix A[1:4, 1:4]:")
print(csr_A[1:4, 1:4].toarray())

# 7. MODIFYING SPARSE MATRICES
print("\n\n7. MODIFYING SPARSE MATRICES")
print("-" * 70)

# LIL format is best for modifications
lil_matrix = sparse.lil_matrix((5, 5))
lil_matrix[0, 1] = 5
lil_matrix[2, 3] = 10
lil_matrix[4, 4] = 15
print("\nModified LIL matrix:")
print(lil_matrix.toarray())

# Convert to CSR for efficient operations
csr_modified = lil_matrix.tocsr()
print("Converted to CSR for operations")

# 8. SPARSE MATRIX PROPERTIES
print("\n\n8. SPARSE MATRIX PROPERTIES")
print("-" * 70)

print(f"Shape: {csr_A.shape}")
print(f"Number of non-zeros (nnz): {csr_A.nnz}")
print(f"Density: {csr_A.nnz / (csr_A.shape[0] * csr_A.shape[1]):.2%}")
print(f"Format: {csr_A.format}")
print(f"Data type: {csr_A.dtype}")
print(f"Size in memory: ~{csr_A.data.nbytes + csr_A.indices.nbytes + csr_A.indptr.nbytes} bytes")

dense_size = dense_A.nbytes
sparse_size = csr_A.data.nbytes + csr_A.indices.nbytes + csr_A.indptr.nbytes
print(f"\nMemory savings: {(1 - sparse_size/dense_size)*100:.1f}%")

# 9. CONVERSION BETWEEN FORMATS
print("\n\n9. CONVERSION BETWEEN FORMATS")
print("-" * 70)

print("Converting between formats:")
print(f"  CSR -> CSC: {type(csr_A.tocsc())}")
print(f"  CSR -> COO: {type(csr_A.tocoo())}")
print(f"  CSR -> LIL: {type(csr_A.tolil())}")
print(f"  CSR -> DOK: {type(csr_A.todok())}")
print(f"  CSR -> Dense: {type(csr_A.toarray())}")

# 10. LINEAR ALGEBRA OPERATIONS
print("\n\n10. LINEAR ALGEBRA OPERATIONS")
print("-" * 70)

from scipy.sparse import linalg

# Norm
print(f"Frobenius norm of A: {linalg.norm(csr_A):.2f}")

# Matrix-vector multiplication
v = np.array([1, 2, 3, 4, 5])
result = csr_A.dot(v)
print(f"\nA × v = {result}")

# Solving sparse linear systems (Ax = b)
A_system = sparse.csr_matrix([
    [4, 1, 0],
    [1, 3, 1],
    [0, 1, 2]
])
b = np.array([1, 2, 3])
x = linalg.spsolve(A_system, b)
print(f"\nSolving Ax = b:")
print(f"  Solution x: {x}")
print(f"  Verification Ax: {A_system.dot(x)}")

# 11. SPARSE MATRIX CONSTRUCTION UTILITIES
print("\n\n11. SPARSE MATRIX CONSTRUCTION UTILITIES")
print("-" * 70)

# Block diagonal
block1 = sparse.csr_matrix([[1, 2], [3, 4]])
block2 = sparse.csr_matrix([[5, 6], [7, 8]])
block_diag = sparse.block_diag([block1, block2])
print("\nBlock diagonal matrix:")
print(block_diag.toarray())

# Kronecker product
kron = sparse.kron(sparse.eye(2), csr_A)
print(f"\nKronecker product shape: {kron.shape}")
print(f"Non-zeros: {kron.nnz}")

# Horizontal and vertical stacking
hstack = sparse.hstack([csr_A, csr_B])
print(f"\nHorizontal stack shape: {hstack.shape}")

vstack = sparse.vstack([csr_A, csr_B])
print(f"Vertical stack shape: {vstack.shape}")

# 12. PERFORMANCE COMPARISON
print("\n\n12. PERFORMANCE COMPARISON")
print("-" * 70)

import time

# Create larger matrices
n = 1000
density = 0.01
large_sparse = sparse.random(n, n, density=density, format='csr', random_state=42)
large_dense = large_sparse.toarray()

# Sparse multiplication
start = time.time()
result_sparse = large_sparse.dot(large_sparse)
sparse_time = time.time() - start

# Dense multiplication
start = time.time()
result_dense = large_dense.dot(large_dense)
dense_time = time.time() - start

print(f"Matrix size: {n}×{n} with {density*100}% density")
print(f"Sparse multiplication time: {sparse_time*1000:.2f} ms")
print(f"Dense multiplication time: {dense_time*1000:.2f} ms")
print(f"Speedup: {dense_time/sparse_time:.1f}x faster with sparse")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
