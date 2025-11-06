import numpy as np
import matplotlib.pyplot as plt
from scipy import io, special, linalg
from scipy.sparse import csr_matrix, csc_matrix

print("=" * 60)
print("MATPLOTLIB EXERCISES")
print("=" * 60)

# Exercise 1: Simple plots of sin(x) and cos(x)
print("\n1. Simple Sin and Cos Plot")
X = np.linspace(-np.pi, np.pi, 256, endpoint=True)
C, S = np.cos(X), np.sin(X)

plt.figure(figsize=(10, 6))
plt.plot(X, C, label='cos(x)')
plt.plot(X, S, label='sin(x)')
plt.title('Exercise 1: Simple Sin and Cos')
plt.legend()
plt.grid(True)
plt.show()

# Exercise 2: Exploring figure settings
print("\n2. Customized Plot with Settings")
plt.figure(figsize=(8, 6), dpi=80)
plt.subplot(1, 1, 1)
plt.plot(X, C, color="blue", linewidth=1.0, linestyle="-")
plt.plot(X, S, color="green", linewidth=1.0, linestyle="-")
plt.xlim(-4.0, 4.0)
plt.xticks(np.linspace(-4, 4, 9, endpoint=True))
plt.ylim(-1.0, 1.0)
plt.yticks(np.linspace(-1, 1, 5, endpoint=True))
plt.title('Exercise 2: Customized Settings')
plt.grid(True, alpha=0.3)
plt.savefig("exercise_2.png", dpi=72)
plt.show()
print("Saved as exercise_2.png")

# Exercise 3: Adding legends
print("\n3. Plot with Legends")
plt.figure(figsize=(10, 6))
plt.plot(X, C, color="blue", linewidth=2.5, linestyle="-", label="cosine")
plt.plot(X, S, color="red", linewidth=2.5, linestyle="-", label="sine")
plt.legend(loc='upper left')
plt.title('Exercise 3: With Legends')
plt.grid(True, alpha=0.3)
plt.show()

# Exercise 4: Regular Plots
print("\n4. Regular Plots with Alpha")
n = 256
X = np.linspace(-np.pi, np.pi, n, endpoint=True)
Y = np.sin(2 * X)

plt.figure(figsize=(10, 6))
plt.plot(X, Y + 1, color='blue', alpha=1.00, label='sin(2x) + 1')
plt.plot(X, Y - 1, color='blue', alpha=1.00, label='sin(2x) - 1')
plt.title('Exercise 4: Regular Plots')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Exercise 5: Scatter Plot
print("\n5. Scatter Plot")
n = 1024
X_scatter = np.random.normal(0, 1, n)
Y_scatter = np.random.normal(0, 1, n)

plt.figure(figsize=(10, 6))
plt.scatter(X_scatter, Y_scatter, alpha=0.5)
plt.title('Exercise 5: Scatter Plot (Normal Distribution)')
plt.xlabel('X')
plt.ylabel('Y')
plt.grid(True, alpha=0.3)
plt.show()

# Exercise 6: Bar Chart
print("\n6. Bar Chart")
n = 12
X_bar = np.arange(n)
Y1 = (1 - X_bar / float(n)) * np.random.uniform(0.5, 1.0, n)
Y2 = (1 - X_bar / float(n)) * np.random.uniform(0.5, 1.0, n)

plt.figure(figsize=(10, 6))
plt.bar(X_bar, Y1, facecolor='#9999ff', edgecolor='white', label='Positive')
plt.bar(X_bar, -Y2, facecolor='#ff9999', edgecolor='white', label='Negative')
plt.title('Exercise 6: Bar Chart')
plt.legend()
plt.axhline(y=0, color='black', linewidth=0.5)
plt.show()

# Exercise 7: Plot tan(x), cot(x), sec(x), cosec(x)
print("\n7. Trigonometric Functions")
x_vals = np.array([-np.pi, -np.pi/2, -np.pi/4, 0, np.pi/4, np.pi/2, np.pi])

# Calculate trig functions with error handling
tan_vals = np.tan(x_vals)
cot_vals = 1 / np.tan(x_vals)
sec_vals = 1 / np.cos(x_vals)
csc_vals = 1 / np.sin(x_vals)

# Create continuous x for smooth plotting
x_continuous = np.linspace(-np.pi, np.pi, 1000)
tan_cont = np.tan(x_continuous)
cot_cont = 1 / np.tan(x_continuous)
sec_cont = 1 / np.cos(x_continuous)
csc_cont = 1 / np.sin(x_continuous)

# Clip values for better visualization
tan_cont = np.clip(tan_cont, -10, 10)
cot_cont = np.clip(cot_cont, -10, 10)
sec_cont = np.clip(sec_cont, -10, 10)
csc_cont = np.clip(csc_cont, -10, 10)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].plot(x_continuous, tan_cont, 'b-', linewidth=2)
axes[0, 0].scatter(x_vals, np.clip(tan_vals, -10, 10), color='red', s=50, zorder=5)
axes[0, 0].set_title('tan(x)')
axes[0, 0].set_ylim(-10, 10)
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axhline(y=0, color='k', linewidth=0.5)
axes[0, 0].axvline(x=0, color='k', linewidth=0.5)

axes[0, 1].plot(x_continuous, cot_cont, 'g-', linewidth=2)
axes[0, 1].scatter(x_vals[x_vals != 0], np.clip(cot_vals[x_vals != 0], -10, 10), color='red', s=50, zorder=5)
axes[0, 1].set_title('cot(x)')
axes[0, 1].set_ylim(-10, 10)
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].axhline(y=0, color='k', linewidth=0.5)
axes[0, 1].axvline(x=0, color='k', linewidth=0.5)

axes[1, 0].plot(x_continuous, sec_cont, 'r-', linewidth=2)
axes[1, 0].scatter(x_vals[np.cos(x_vals) != 0], np.clip(sec_vals[np.cos(x_vals) != 0], -10, 10), color='blue', s=50, zorder=5)
axes[1, 0].set_title('sec(x)')
axes[1, 0].set_ylim(-10, 10)
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axhline(y=0, color='k', linewidth=0.5)
axes[1, 0].axvline(x=0, color='k', linewidth=0.5)

axes[1, 1].plot(x_continuous, csc_cont, 'm-', linewidth=2)
axes[1, 1].scatter(x_vals[np.sin(x_vals) != 0], np.clip(csc_vals[np.sin(x_vals) != 0], -10, 10), color='orange', s=50, zorder=5)
axes[1, 1].set_title('cosec(x)')
axes[1, 1].set_ylim(-10, 10)
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(y=0, color='k', linewidth=0.5)
axes[1, 1].axvline(x=0, color='k', linewidth=0.5)

plt.tight_layout()
plt.show()

# Exercise 8: Bar chart from table
print("\n8. Bar Chart from Table Data")
methods = ['A', 'B', 'C', 'D']
result1 = [2, 5, 8, 5]
result2 = [3, 2, 5, 7]

x_pos = np.arange(len(methods))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x_pos - width/2, result1, width, label='Result1', color='skyblue', edgecolor='black')
plt.bar(x_pos + width/2, result2, width, label='Result2', color='lightcoral', edgecolor='black')

plt.xlabel('Methods')
plt.ylabel('Results')
plt.title('Exercise 8: Comparison of Results by Method')
plt.xticks(x_pos, methods)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.show()

print("\n" + "=" * 60)
print("SCIPY EXERCISES")
print("=" * 60)

# SciPy Exercise 1: I/O operations
print("\n1. SciPy I/O Operations")
ones_array = np.ones((4, 4))
print("Created 4x4 ones array:")
print(ones_array)

# Save to file
np.savetxt('test.txt', ones_array)
print("\nArray saved to test.txt")

# Load from file
loaded_array = np.loadtxt('test.txt')
print("\nLoaded array from test.txt:")
print(loaded_array)

# SciPy Exercise 2: Cube roots
print("\n2. Cube Roots using SciPy Special Package")
numbers = [27, 64, 891]
cube_roots = special.cbrt(numbers)
for num, root in zip(numbers, cube_roots):
    print(f"Cube root of {num} = {root:.4f}")

# SciPy Exercise 3: Determinant
print("\n3. Matrix Determinant")
matrix_a = np.array([[4, 5], [3, 2]])
matrix_b = np.array([[4, 5], [3, 2]])
print("Matrix A:")
print(matrix_a)
det_a = linalg.det(matrix_a)
print(f"Determinant of A: {det_a:.4f}")

# SciPy Exercise 4: Matrix Inverse
print("\n4. Matrix Inverse")
inv_a = linalg.inv(matrix_a)
print("Inverse of Matrix A:")
print(inv_a)
print("\nVerification (A * A_inv should be identity):")
print(np.dot(matrix_a, inv_a))

# SciPy Exercise 5: Eigenvalues and Eigenvectors
print("\n5. Eigenvalues and Eigenvectors")
matrix = np.array([[5, 4], [6, 3]])
print("Matrix:")
print(matrix)
eigenvalues, eigenvectors = linalg.eig(matrix)
print("\nEigenvalues:")
print(eigenvalues)
print("\nEigenvectors:")
print(eigenvectors)

# SciPy Exercise 6: Sparse Matrices
print("\n6. Sparse Matrices")
# Create sparse matrices
A_dense = np.array([[1, 0, 0, 2],
                    [0, 0, 3, 0],
                    [4, 5, 0, 0]])
B_dense = np.array([[1, 2, 0],
                    [0, 0, 3],
                    [4, 0, 5],
                    [0, 6, 0]])

A_sparse = csr_matrix(A_dense)
B_sparse = csc_matrix(B_dense)

print("\nSparse Matrix A (CSR format):")
print("Dense representation:")
print(A_dense)
print("\nSparse representation:")
print(A_sparse)
print(f"Number of non-zero elements: {A_sparse.nnz}")

print("\nSparse Matrix B (CSC format):")
print("Dense representation:")
print(B_dense)
print("\nSparse representation:")
print(B_sparse)
print(f"Number of non-zero elements: {B_sparse.nnz}")

# Matrix operations with sparse matrices
print("\nSparse Matrix Operations:")
C_sparse = A_sparse.dot(B_sparse)
print("A × B (result):")
print(C_sparse.toarray())

print("\nTranspose of A:")
print(A_sparse.T.toarray())

print("\nShape of A:", A_sparse.shape)
print("Data type:", A_sparse.dtype)
print("Storage format:", A_sparse.format)

print("\n" + "=" * 60)
print("ALL EXERCISES COMPLETED!")
print("=" * 60)
