import numpy as np


def kron_all(matrices):
    result = matrices[0]
    for M in matrices[1:]:
        result = np.kron(result, M)
    return result

def sample(state, num_samples):
    probabilities = np.abs(state)**2
    indices = rng.choice(2**n, size=num_samples, p=probabilities)

    snapshots = []
    for index in indices:
        bits = format(index, f"0{n}b")
        snapshots.append([int(b) for b in bits])
    
    return np.array(snapshots)

def amplitude(s, tensors):
    n = len(s)

    result = tensors[0][:, s[0], :]

    for i in range(1, n):
        result = result @ tensors[i][:, s[i], :]
    
    return result[0, 0]

def backprop(s, tensors):
    n = len(tensors)
    M = [tensors[i][:, s[i], :] for i in range(n)]

    lefts = [None] * n
    L = np.ones((1, 1))
    for i in range(n):
        lefts[i] = L
        L = L @ M[i]
    
    rights = [None] * n
    R = np.ones((1, 1))
    for i in range(n - 1, -1, -1):
        rights[i] = R
        R = M[i] @ R
    
    dA = [np.zeros_like(A) for A in tensors]
    for i in range(n):
        dA[i][:, s[i], :] = np.outer(lefts[i], rights[i])

    return dA

def mps_to_state(tensors):
    state = tensors[0]
    for A in tensors[1:]:
        state = np.tensordot(state, A, axes=([-1], [0]))
    return state.reshape(-1)


n = 4

ghz = np.zeros(2**n)
ghz[0] = ghz[-1] = 1 / np.sqrt(2)

H = np.array([
    [1, 1],
    [1, -1]
]) / np.sqrt(2)


rng = np.random.default_rng(0)

Z_data = sample(ghz, 500)
X_data = sample(kron_all([H] * n) @ ghz, 500)
all_s = [[int(b) for b in format(i, f"0{n}b")] for i in range(2**n)]


bond = 2
epochs = 30
lr = 0.05

for use_x in [False, True]:
    shapes = [(1, 2, bond)] + [(bond, 2, bond)] * (n - 2) + [(bond, 2, 1)]
    tensors = [rng.normal(scale=0.5, size=shape) + 1j * rng.normal(scale=0.5, size=shape) for shape in shapes]

    data = [(s, "Z") for s in Z_data]
    if use_x:
        data += [(s, "X") for s in X_data]
    rng.shuffle(data)

    for epoch in range(epochs):
        loss = 0.0

        for s, basis in data:
            # Total over all 16 bitstrings, and its gradient
            total = 0.0
            dtotal = [np.zeros_like(A) for A in tensors]
            for t in all_s:
                psi_t = amplitude(t, tensors)
                dpsi_t = backprop(t, tensors)
                total += np.abs(psi_t)**2
                for i in range(n):
                    dtotal[i] += 2 * psi_t.conj() * dpsi_t[i]

            # Forward pass
            if basis == "Z":
                measured = tensors
            else:
                measured = [np.einsum("ij,ajb->aib", H, A) for A in tensors]

            psi = amplitude(s, measured)
            p = np.abs(psi)**2 / total

            # Loss
            loss += -np.log(p)

            # Backward pass
            dpsi = backprop(s, measured)
            if basis == "X":
                dpsi = [np.einsum("ij,aib->ajb", H, dA) for dA in dpsi]

            # Gradient descent update
            for i in range(n):
                tensors[i] -= lr * (-2 * dpsi[i] / psi + dtotal[i] / total).conj()
            
        print(f"X: {use_x} | Epoch: {epoch:5d} | Loss: {loss:.6f}")
    
    state = mps_to_state(tensors)
    state = state / np.linalg.norm(state)
    fidelity = np.abs(np.vdot(ghz, state))**2
    print(f"X: {use_x} | Fidelity: {fidelity:.4f} | 0000: {state[0]:.3f} | 1111: {state[-1]:.3f}")
    print()
