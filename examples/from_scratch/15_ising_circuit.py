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

def RY(theta):
    return np.array([
        [np.cos(theta/2), np.sin(-theta/2)],
        [np.sin(theta/2), np.cos(theta/2)]
    ])

def circuit(state, thetas, use_cnot):
    num_layers, n = thetas.shape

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

    cnots = [kron_all([I] * q + [CNOT] + [I] * (n - q - 2)) for q in range(n - 1)]

    Z1 = kron_all([Z] + [I] * (n - 1))
    Z2 = kron_all([I, Z] + [I] * (n - 2))
    observables = [Z1, Z2]

    for layer in range(num_layers):
        # Rotation layer
        state = kron_all(
            [RY(thetas[layer, q]) for q in range(n)]
        ) @ state


        # CNOT layer
        if use_cnot:
            for C in cnots:
                state = C @ state
        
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

fig, ax = plt.subplots(figsize=(7, 5))


num_layers = 3
epochs = 40
lr = 0.05

for use_cnot in [False, True]:
    thetas = rng.uniform(-np.pi, np.pi, (num_layers, n))

    for epoch in range(epochs):
        loss = 0.0

        for i in range(len(X)):
            x = X[i]

            # Forward pass
            z = circuit(x, thetas, use_cnot)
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
                        circuit(x, temp_thetas_plus, use_cnot=use_cnot)
                        - circuit(x, temp_thetas_minus, use_cnot=use_cnot)
                    ) / 2
            
            # Gradient descent update
            thetas -= lr * dthetas
        
        print(f"CNOT: {use_cnot} | Epoch: {epoch:5d} | Loss: {loss:.6f}")
    
    p_scan = np.array([softmax(circuit(x, thetas, use_cnot)) for x in X_scan])
    ax.plot(h_scan, p_scan[:, 1], "o-", label=f"CNOT {use_cnot}")


ax.axvspan(0.2, 0.7, color="gray", alpha=0.2, label="Training h")
ax.axvspan(1.3, 2.0, color="gray", alpha=0.2)
ax.axvline(1.0, color="k", linestyle="--", label="h = 1")
ax.set_xlabel("h")
ax.set_ylabel("P(disordered)")
ax.set_title("Ising Phase Classifier")
ax.legend()
plt.show()
