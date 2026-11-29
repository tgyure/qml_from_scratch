import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons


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

def circuit(x, thetas, use_cnot):
    num_layers = (len(thetas) - 1) // 2

    # Setup state and observables
    up = np.array([1, 0], dtype=complex)

    Z = np.array([
        [1, 0],
        [0, -1]
    ])

    Z2 = np.kron(np.eye(2), Z)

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

    return np.vdot(state, Z2 @ state).real

def mse_loss(y, y_hat):
    return 0.5 * np.mean((y_hat - y) ** 2)


X, y = make_moons(
    n_samples=500,
    noise=0.2,
    random_state=0
)
X = (X - X.min(0)) / (X.max(0) - X.min(0))

N = X.shape[0]


total_layers = [1, 3, 5]

fig, axes = plt.subplots(2, len(total_layers), figsize=(12, 8))
xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
grid = np.c_[xx.ravel(), yy.ravel()]


rng = np.random.default_rng(42)
epochs = 100
lr = 0.5

for row, use_cnot in enumerate([False, True]):

    for col, num_layers in enumerate(total_layers):
        thetas = rng.uniform(-np.pi, np.pi, 2 * num_layers + 1)

        for epoch in range(epochs):
            loss = 0.0

            for n in range(N):
                x = X[n]

                # Forward pass
                z = circuit(x, thetas, use_cnot)
                y_hat = (1 - z) / 2

                # Loss
                loss += mse_loss(y[n], y_hat)

                # Backward pass
                delta = (y_hat - y[n]) * (-0.5)

                s = np.pi / 2
                dthetas = np.zeros_like(thetas)

                for i in range(len(thetas)):
                    temp_thetas_plus = thetas.copy()
                    temp_thetas_minus = thetas.copy()

                    temp_thetas_plus[i] += s
                    temp_thetas_minus[i] -= s

                    dthetas[i] = delta * (
                        circuit(x, temp_thetas_plus, use_cnot)
                        - circuit(x, temp_thetas_minus, use_cnot)
                    ) / 2

                # Gradient descent update
                thetas -= lr * dthetas

            if epoch % 10 == 0:
                print(f"CNOT: {use_cnot} | Layers: {num_layers} | Epoch: {epoch:5d} | Loss: {loss:.6f}")

        ax = axes[row, col]
        z_grid = np.array([circuit(p, thetas, use_cnot) for p in grid])
        y_grid = ((1 - z_grid) / 2).reshape(xx.shape)
        ax.contourf(xx, yy, y_grid, levels=50)
        ax.contour(xx, yy, y_grid, levels=[0.5], colors="k")
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", s=10)
        ax.set_title(f"CNOT {use_cnot}, layers {num_layers}")

        print()

plt.tight_layout()
plt.show()
