from pathlib import Path
import numpy as np


def make_windows(encoded_text, sequence_length):
    inputs = []
    targets = []

    for start in range(len(encoded_text) - sequence_length):
        end = start + sequence_length

        inputs.append(encoded_text[start:end])
        targets.append(encoded_text[end])

    x_ids = np.asarray(inputs, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)

    return x_ids, y

def forward(x, A, W):
    h = start
    hs = [h]

    for c in x:
        h = h @ A[:, c, :]
        hs.append(h)
    
    return hs, h @ W

def backprop(x, hs, A, W, delta):
    dA = np.zeros_like(A)
    g = W @ delta

    for t in range(len(x) - 1, -1, -1):
        c = x[t]
        dA[:, c, :] += np.outer(hs[t], g)
        g = A[:, c, :] @ g

    dW = np.outer(hs[-1], delta)

    return dA, dW

def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

def generate_text(seed, n_characters=300, temperature=1.0):
    window = np.array(
        [char_to_id[c] for c in seed[-sequence_length:]], dtype=np.int64
    )
    generated = seed

    for _ in range(n_characters):
        # Model output
        _, f = forward(window, A, W)
        p = softmax(f)

        # Adjust sampling probabilities using temperature
        scores = np.log(np.maximum(p, 1e-12))
        scores /= temperature
        scores -= np.max(scores)

        p = np.exp(scores)
        p /= np.sum(p)

        next_id = rng.choice(vocab_size, p=p)
        generated += id_to_char[next_id]

        window = np.concatenate([window[1:], [next_id]])

    return generated


# Load dataset
rng = np.random.default_rng(0)

repo_root = Path(__file__).resolve().parents[2]
data_dir = repo_root / "data" / "16_rnn_mps"
text_path = data_dir / "language_data.txt"
text = text_path.read_text(encoding="utf-8").lower()
text = " ".join(text.split())

print(f"Loaded {len(text):,} characters")


# Character vocabulary
characters = sorted(set(text))
vocab_size = len(characters)

char_to_id = {
    character: i
    for i, character in enumerate(characters)
}
id_to_char = {
    i: character
    for i, character in enumerate(characters)
}

encoded_text = np.array(
    [char_to_id[character] for character in text], dtype=np.int64
)


# Split dataset
train_end = int(0.7 * len(encoded_text))
val_end = int(0.85 * len(encoded_text))

train_text = encoded_text[:train_end]
val_text = encoded_text[train_end:val_end]
test_text = encoded_text[val_end:]


# Create sequences
sequence_length = 10

X_train, y_train = make_windows(train_text, sequence_length)
X_val, y_val = make_windows(val_text, sequence_length)
X_test, y_test = make_windows(test_text, sequence_length)


# Initialize MPS
bond = 32
start = np.ones(bond) / np.sqrt(bond)

I = np.eye(bond)
A = np.stack([I] * vocab_size, axis=1) + 0.01 * rng.normal(size=(bond, vocab_size, bond))

W = rng.normal(scale=0.1, size=(bond, vocab_size))


# Training settings
lr = 0.01
epochs = 8


for epoch in range(epochs):
    loss = 0.0

    for i in rng.permutation(len(X_train)):
        x = X_train[i]
        y = y_train[i]

        # Forward pass
        hs, f = forward(x, A, W)
        p = softmax(f)

        # Loss
        loss += -np.log(p[y])

        # Backward pass
        delta = p - np.eye(vocab_size)[y]
        dA, dW = backprop(x, hs, A, W, delta)

        # Gradient descent update
        A -= lr * dA
        W -= lr * dW
    
    loss /= len(X_train)

    val_loss = 0.0
    for x, y, in zip(X_val, y_val):
        _, f = forward(x, A, W)
        val_loss += -np.log(softmax(f)[y])
    val_loss /= len(X_val)

    print(f"Epoch: {epoch:5d} | Training loss: {loss:.6f} | Validation loss: {val_loss:.6f}")


# Test on unseen text
test_loss = 0.0
correct = 0
for x, y in zip(X_test, y_test):
    _, f = forward(x, A, W)
    p = softmax(f)

    test_loss += -np.log(p[y])
    correct += np.argmax(p) == y
test_loss /= len(X_test)

print(f"\nTest cross-entropy: {test_loss:.4f}")
print(f"Test accuracy: {correct / len(X_test):.2%}")


# Generate text
seed = text[:sequence_length]
print("Seed window:", seed)

for temperature in (0.5, 1.0):
    print(f"\nTemperature: {temperature}")
    print(generate_text(seed, temperature=temperature))
