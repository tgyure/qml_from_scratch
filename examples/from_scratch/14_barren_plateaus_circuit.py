import numpy as np
import matplotlib.pyplot as plt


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

def circuit(thetas):
    num_layers, n = thetas.shape

    # State, gates, and observables
    up = np.array([1, 0])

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
    Z_all = kron_all([Z] * n)
    observables = [Z1, Z_all]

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
        
    return np.array(
        [np.vdot(state, O @ state).real for O in observables]
    )


rng = np.random.default_rng(42)
s = np.pi / 2
num_samples = 200
qubit_counts = [2, 4, 6, 8]

results = {
    "shallow": [],
    "deep": []
}

for n in qubit_counts:
    for depth, num_layers in [("shallow", 2), ("deep", 4 * n)]:
        gradients = []

        for _ in range(num_samples):
            thetas = rng.uniform(0, 2 * np.pi, size=(num_layers, n))
            thetas_plus = thetas.copy()
            thetas_minus = thetas.copy()

            thetas_plus[0, 0] += s
            thetas_minus[0, 0] -= s

            dthetas = (
                circuit(thetas_plus) - circuit(thetas_minus)
            ) / 2
            
            gradients.append(dthetas)
        
        results[depth].append(
            np.var(gradients, axis=0)
            )

shallow = np.array(results["shallow"])
deep = np.array(results["deep"])

plt.figure(figsize=(7, 5))
plt.semilogy(qubit_counts, shallow[:, 0], "o-", label="shallow, Z1")
plt.semilogy(qubit_counts, shallow[:, 1], "o-", label="shallow, Z_all")
plt.semilogy(qubit_counts, deep[:, 0], "o-", label="deep, Z1")
plt.semilogy(qubit_counts, deep[:, 1], "o-", label="deep, Z_all")
plt.xlabel("Number of qubits")
plt.ylabel("Variance of gradient")
plt.title("Barren Plateaus")
plt.legend()
plt.show()
