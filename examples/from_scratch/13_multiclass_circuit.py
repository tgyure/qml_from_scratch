import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs


def RY(theta):
    return np.array([
        [np.cos(theta/2), np.sin(-theta/2)],
        [np.sin(theta/2), np.cos(theta/2)]
    ])

def CNOT(state):
    gate = np.array(
        [[1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]],
        dtype=complex
    )

    return gate @ state

def circuit(x, thetas, num_classes, use_cnot):
    num_layers = (len(thetas) - 1) // 2

    # Setup state and observables
    up = np.array([1, 0], dtype=complex)

    Z = np.array([
        [1, 0],
        [0, -1]
    ])

    Z1 = np.kron(Z, np.eye(2))
    Z2 = np.kron(np.eye(2), Z)
    Z1Z2 = np.kron(Z, Z)

    observables = [Z1, Z2, Z1Z2]

    # Encoding layer
    state = np.kron(
        RY(np.pi * x[0]) @ up,
        RY(np.pi * x[1]) @ up
    )

    for i in range(0, 2 * num_layers, 2):
        # Rotation layer
        state = np.kron(RY(thetas[i]), RY(thetas[i + 1])) @ state

        # CNOT layer
        if use_cnot:
            state = CNOT(state)

        # Re-encoding layer
        state = np.kron(RY(np.pi * x[0]), RY(np.pi * x[1])) @ state
    
    # Output layer
    state = np.kron(np.eye(2), RY(thetas[-1])) @ state

    return 5 * np.array([np.vdot(state, O @ state).real for O in observables[:num_classes]])

def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


num_clusters = 3

X, y = make_blobs(
    n_samples=600,
    centers=num_clusters,
    cluster_std=0.5,
    random_state=42
)
X = (X - X.min(0)) / (X.max(0) - X.min(0))

N = X.shape[0]


rng = np.random.default_rng(42)
epochs = 100
lr = 0.05

num_layers = 2
thetas = rng.uniform(-np.pi, np.pi, 2 * num_layers + 1)

for epoch in range(epochs):
    loss = 0.0

    for n in range(N):
        x = X[n]

        # Forward pass
        z = circuit(x, thetas, num_clusters, use_cnot=True)
        p = softmax(z)

        # Loss
        loss += -np.log(p[y[n]])

        # Backward pass
        delta = p - np.eye(num_clusters)[y[n]]

        s = np.pi / 2
        dthetas = np.zeros_like(thetas)

        for i in range(len(thetas)):
            temp_thetas_plus = thetas.copy()
            temp_thetas_minus = thetas.copy()

            temp_thetas_plus[i] += s
            temp_thetas_minus[i] -= s

            dthetas[i] = delta @ (
                circuit(x, temp_thetas_plus, num_clusters, use_cnot=True)
                - circuit(x, temp_thetas_minus, num_clusters, use_cnot=True)
            ) / 2
        
        # Gradient descent update
        thetas -= lr * dthetas

    if epoch % 10 == 0:
        print(f"Epoch: {epoch:5d} | Loss: {loss:.6f}")


xx, yy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
grid = np.c_[xx.ravel(), yy.ravel()]

grid_scores = np.array([circuit(pt, thetas, num_clusters, use_cnot=True) for pt in grid])
regions = np.argmax(grid_scores, axis=1).reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, regions, alpha=0.3, levels=np.arange(num_clusters + 1) - 0.5)
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k")
plt.title("Multiclass Circuit Classifier")
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()
