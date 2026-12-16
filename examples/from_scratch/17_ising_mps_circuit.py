import numpy as np
import matplotlib.pyplot as plt


def kron_all(matrices):
    result = matrices[0]
    for M in matrices[1:]:
        result = np.kron(result, M)
    return result

def ground_state(h, n):
    I = np.eye(2)
    X = np.array([
        [0, 1],
        [1, 0]
    ])
    Z = np.array([
        [1, 0],
        [0, -1]
    ])

    H = np.zeros((2**n, 2**n))
    for q in range(n - 1):
        H -= kron_all([I] * q + [Z, Z] + [I] * (n - q - 2))
    for q in range(n):
        H -= h * kron_all([I] * q + [X] + [I] * (n - q - 1))
    
    energies, vectors = np.linalg.eigh(H)
    return vectors[:, 0]

def state_to_mps(state, n_spins, max_bond, tol=1e-12):
    tensors = []
    remainder = state.reshape(1, -1)
    left_bond = 1

    for site in range(n_spins - 1):
        matrix = remainder.reshape(left_bond * 2, -1)
        U, s, Vh = np.linalg.svd(matrix, full_matrices=False)

        right_bond = max(1, int(np.count_nonzero(s > tol)))
        right_bond = min(right_bond, max_bond)

        U = U[:, :right_bond]
        s = s[:right_bond]
        Vh = Vh[:right_bond, :]

        A = U.reshape(left_bond, 2, right_bond)
        tensors.append(A)

        remainder = np.diag(s) @ Vh
        left_bond = right_bond
    
    tensors.append(remainder.reshape(left_bond, 2, 1))

    return tensors

def mps_to_state(tensors):
    state = tensors[0]
    for A in tensors[1:]:
        state = np.tensordot(state, A, axes=([-1], [0]))
    return state.reshape(-1)

def RY(theta):
    return np.array([
        [np.cos(theta/2), np.sin(-theta/2)],
        [np.sin(theta/2), np.cos(theta/2)]
    ])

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

def circuit_mps(x, thetas, max_bond):
    num_layers, n = thetas.shape

    # Gates and observables
    I = np.eye(2)

    Z = np.array([
        [1, 0],
        [0, -1]
    ])

    CNOT = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]
    ])

    Z1 = kron_all([Z] + [I] * (n - 1))
    Z2 = kron_all([I, Z] + [I] * (n - 2))
    observables = [Z1, Z2]

    # Initialize
    tensors = x.copy()

    for layer in range(num_layers):
        # Rotation layer
        for q in range(n):
            tensors[q] = np.einsum("ij,ajb->aib", RY(thetas[layer, q]), tensors[q])
        
        # CNOT layer
        for q in range(n - 1):
            mps_CNOT(tensors, CNOT, q, q + 1, max_bond)
    
    # Convert MPS to a state
    state = mps_to_state(tensors)
    state = state / np.linalg.norm(state)
    
    return 5 * np.array(
        [np.vdot(state, O @ state).real for O in observables]
    )

def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


n = 6
h_train = np.concatenate([
    np.linspace(0.2, 0.7, 10),
    np.linspace(1.3, 2.0, 10)
])

X = np.array([ground_state(h, n) for h in h_train])
y = np.array([0 if h < 1 else 1 for h in h_train])

rng = np.random.default_rng(0)
indices = np.arange(len(X))
rng.shuffle(indices)
X = X[indices]
y = y[indices]


h_scan = np.linspace(0.05, 2.0, 40)
X_scan = np.array([ground_state(h, n) for h in h_scan])
max_bonds = [1, 2, 4, 2**n]

fig, ax = plt.subplots(figsize=(7, 5)) 


num_layers = 3
epochs = 40
lr = 0.05

initial_thetas = rng.uniform(-np.pi, np.pi, (num_layers, n))

for max_bond in max_bonds:
    thetas = initial_thetas.copy()

    for epoch in range(epochs):
        loss = 0.0

        for i in range(len(X)):
            x = state_to_mps(X[i], n, max_bond)

            # Forward pass
            z = circuit_mps(x, thetas, max_bond)
            p = softmax(z)

            # Loss
            loss += -np.log(p[y[i]])

            # Backward pass
            delta = p - np.eye(2)[y[i]]

            s = np.pi / 2
            dthetas = np.zeros_like(thetas)

            for layer in range(num_layers):
                for q in range(n):
                    temp_thetas_plus = thetas.copy()
                    temp_thetas_minus = thetas.copy()

                    temp_thetas_plus[layer, q] += s
                    temp_thetas_minus[layer, q] -= s

                    dthetas[layer, q] = delta @ (
                        circuit_mps(x, temp_thetas_plus, max_bond)
                        - circuit_mps(x, temp_thetas_minus, max_bond)
                    ) / 2
            
            # Gradient descent update
            thetas -= lr * dthetas

        print(f"Bond: {max_bond} | Epoch: {epoch:5d} | Loss: {loss:.6f}")

    p_scan = np.array([softmax(circuit_mps(state_to_mps(x, n, max_bond), thetas, max_bond)) for x in X_scan])
    ax.plot(h_scan, p_scan[:, 1], "o-", label=f"Bond {max_bond}")


ax.axvspan(0.2, 0.7, color="gray", alpha=0.2, label="Training h")
ax.axvspan(1.3, 2.0, color="gray", alpha=0.2)
ax.axvline(1.0, color="k", linestyle="--", label="h = 1")
ax.set_xlabel("h")
ax.set_ylabel("P(disordered)")
ax.set_title("Ising Phase Classifier")
ax.legend()
plt.show()
