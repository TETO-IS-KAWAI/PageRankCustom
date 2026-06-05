# Basic linear algebra operations

def matrix_vector_multiply(matrix, vector):
    # result[i] = sum_j matrix[i][j] * vector[j]
    # Implements matrix-vector product directly using nested loops
    N = len(vector)
    result = [0.0] * N
    for i in range(N):
        for j in range(N):
            result[i] += matrix[i][j] * vector[j]
    return result

def l1_norm_diff(v1, v2):
    # L1 norm of (v1 - v2): used for convergence check
    return sum(abs(v1[i] - v2[i]) for i in range(len(v1)))


# Transition matrix M
# Pages: A=0, B=1, C=2, D=3
# Links: A->B,C / B->C / C->A / D->none (Dead End)

M = [
    [0.0, 0.0, 1.0, 0.0],
    [0.5, 0.0, 0.0, 0.0],
    [0.5, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0]
]

N = len(M)
d = 0.85          # damping factor
tolerance = 1e-8  # convergence threshold


# Step 1: Dead End correction (M -> M')
# Column j with col_sum=0 violates stochastic matrix condition
# Replace with uniform distribution 1/N to restore column sum = 1

for j in range(N):
    col_sum = sum(M[i][j] for i in range(N))
    if col_sum == 0:
        for i in range(N):
            M[i][j] = 1.0 / N


# Step 2: Power iteration with damping factor (M' -> G, implicit)
# Google matrix: G = d*M' + (1-d)/N * 11^T
# All entries of G > 0 -> Perron-Frobenius theorem applies
#   -> eigenvalue 1 is simple -> unique PageRank vector -> guaranteed convergence
#
# Update rule (expanded from G*v, using sum(v)=1):
#   v_{k+1} = d*(M'*v_k) + (1-d)/N * 1

v = [1.0 / N] * N  # initial vector: uniform distribution, sum = 1

converged_at = -1
for k in range(1, 1001):
    Mv = matrix_vector_multiply(M, v)
    next_v = [d * Mv[i] + (1 - d) / N for i in range(N)]

    diff = l1_norm_diff(next_v, v)
    v = next_v

    if diff < tolerance:
        converged_at = k
        break


# Results

pages = ['A', 'B', 'C', 'D']

print(f"Converged after {converged_at} iterations")
print()
print("PageRank vector (eigenvector of G for eigenvalue 1):")
for i, score in enumerate(v):
    print(f"  Page {pages[i]}: {score:.6f}")
print(f"  Sum: {sum(v):.6f}")

ranked = sorted(enumerate(v), key=lambda x: x[1], reverse=True)
print()
print("Ranking:")
for rank, (i, score) in enumerate(ranked, 1):
    print(f"  {rank}. Page {pages[i]} ({score:.6f})")
