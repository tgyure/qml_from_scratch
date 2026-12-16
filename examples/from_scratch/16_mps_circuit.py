import numpy as np


def kron_all(matrices):
    result = matrices[0]
    for M in matrices[1:]:
        result = np.kron(result, M)
    return result

def RY(theta):
    return np.array([
        [np.cos(theta/2), np.sin(-theta/2)],
        [np.sin(theta/2), np.cos(theta/2)]
    ])

def circuit_vector(thetas):
    num_layers, n = thetas.shape

    # State and gates
    up = np.array([1, 0])

    I = np.eye(2)

    CNOT = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]
    ])

    cnots = [kron_all([I] * q + [CNOT] + [I] * (n - q - 2)) for q in range(n - 1)]

    # Initialize
    state = kron_all([up] * n)

    for layer in range(num_layers):
        # Rotation layer
        state = kron_all(
            [RY(thetas[layer, q]) for q in range(n)]
        ) @ state

        # CNOT layer
        for C in cnots:
            state = C @ state
        
    return state

def mps_CNOT(tensors, CNOT, site_i, site_j, max_bond):
    theta = np.tensordot(tensors[site_i], tensors[site_j], axes=([-1], [0]))
    gate = CNOT.reshape(2, 2, 2, 2)

    theta = np.einsum("ijpq,apqc->aijc", gate, theta)

    left_bond = theta.shape[0]
    right_bond = theta.shape[-1]
    matrix = theta.reshape(left_bond * 2, 2 * right_bond)

    U, s, Vh = np.linalg.svd(matrix, full_matrices=False)
    bond = max(1, int(np.count_nonzero(s > 1e-12)))
    bond = min(bond, max_bond)

    tensors[site_i] = U[:, :bond].reshape(left_bond, 2, bond)
    tensors[site_j] = (np.diag(s[:bond]) @ Vh[:bond, :]).reshape(
        bond, 2, right_bond
    )

def circuit_mps(thetas, max_bond):
    num_layers, n = thetas.shape

    # State, gates, and observables
    up = np.array([1, 0])

    CNOT = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]
    ])

    # Initialize
    tensors = [up.reshape(1, 2, 1) for _ in range(n)]

    for layer in range(num_layers):
        # Rotation layer
        for q in range(n):
            tensors[q] = np.einsum("ij,ajb->aib", RY(thetas[layer, q]), tensors[q])
        
        # CNOT layer
        for q in range(n - 1):
            mps_CNOT(tensors, CNOT, q, q + 1, max_bond)
    
    return tensors

def mps_to_state(tensors):
    state = tensors[0]
    for A in tensors[1:]:
        state = np.tensordot(state, A, axes=([-1], [0]))
    return state.reshape(-1)


n = 10
max_layers = 10
rng = np.random.default_rng(0)
thetas = rng.uniform(0, 2 * np.pi, size=(max_layers, n))

layers = range(1, max_layers + 1)
bonds = []
entropies = []
fidelities = []


for num_layers in layers:
    exact = circuit_vector(thetas[:num_layers])
    s = np.linalg.svd(exact.reshape(2**(n // 2), -1), compute_uv=False)
    p = s**2
    p = p[p > 0]
    entropies.append(-np.sum(p * np.log2(p)))

    tensors = circuit_mps(thetas[:num_layers], max_bond=2**n)
    bonds.append(tensors[n // 2 - 1].shape[2])

    capped = circuit_mps(thetas[:num_layers], max_bond=4)
    psi = mps_to_state(capped)

    fidelities.append(np.abs(np.vdot(exact, psi))**2 / np.vdot(psi, psi).real)

    print(f"Layers: {num_layers:2d} | Middle bond: {bonds[-1]:3d} | Entropy: {entropies[-1]:.2f} bits | Fidelity (bond 4): {fidelities[-1]:.4f}")
