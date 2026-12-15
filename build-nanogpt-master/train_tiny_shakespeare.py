"""Train a tiny character-level RNN language model using NumPy only.

This is a lightweight learning/demo run, not GPT-2 or a Transformer.
Usage: python train_tiny_shakespeare.py --steps 800
"""
import argparse
from pathlib import Path
import time

import numpy as np


class NumpyCharRNN:
    def __init__(self, vocab_size, hidden_size=64, seed=1337):
        rng = np.random.default_rng(seed)
        scale = 0.08
        self.p = {
            "Wxh": rng.normal(0, scale, (hidden_size, vocab_size)).astype(np.float32),
            "Whh": rng.normal(0, scale, (hidden_size, hidden_size)).astype(np.float32),
            "Why": rng.normal(0, scale, (vocab_size, hidden_size)).astype(np.float32),
            "bh": np.zeros(hidden_size, dtype=np.float32),
            "by": np.zeros(vocab_size, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.hidden_size = hidden_size
        self.iteration = 0

    def loss_and_gradients(self, inputs, targets):
        p = self.p
        h_prev = np.zeros(self.hidden_size, dtype=np.float32)
        states = []
        probs = []
        loss = 0.0

        for token, target in zip(inputs, targets):
            h = np.tanh(p["Wxh"][:, token] + p["Whh"] @ h_prev + p["bh"])
            logits = p["Why"] @ h + p["by"]
            logits -= logits.max()
            exp = np.exp(logits)
            prob = exp / exp.sum()
            loss -= np.log(prob[target] + 1e-12)
            states.append((h_prev, h))
            probs.append(prob)
            h_prev = h

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dh_next = np.zeros(self.hidden_size, dtype=np.float32)
        for t in range(len(inputs) - 1, -1, -1):
            h_prev, h = states[t]
            dy = probs[t].copy()
            dy[targets[t]] -= 1.0
            grads["Why"] += np.outer(dy, h)
            grads["by"] += dy
            dh = p["Why"].T @ dy + dh_next
            da = (1.0 - h * h) * dh
            grads["bh"] += da
            grads["Wxh"][:, inputs[t]] += da
            grads["Whh"] += np.outer(da, h_prev)
            dh_next = p["Whh"].T @ da

        scale = 1.0 / len(inputs)
        for grad in grads.values():
            grad *= scale
        return loss * scale, grads

    def update(self, grads, learning_rate=0.003):
        self.iteration += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for name, grad in grads.items():
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * grad
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * grad * grad
            m_hat = self.m[name] / (1.0 - beta1 ** self.iteration)
            v_hat = self.v[name] / (1.0 - beta2 ** self.iteration)
            self.p[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def generate(self, start_token, count, rng):
        h = np.zeros(self.hidden_size, dtype=np.float32)
        token = int(start_token)
        output = [token]
        for _ in range(count):
            h = np.tanh(self.p["Wxh"][:, token] + self.p["Whh"] @ h + self.p["bh"])
            logits = self.p["Why"] @ h + self.p["by"]
            logits -= logits.max()
            prob = np.exp(logits)
            prob /= prob.sum()
            token = int(rng.choice(len(prob), p=prob))
            output.append(token)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data", type=Path, default=None, help="UTF-8 plain-text training corpus (defaults to bundled input.txt)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_path = args.data if args.data is not None else root / "input.txt"
    text = data_path.read_text(encoding="utf-8")
    alphabet = sorted(set(text))
    char_to_id = {char: i for i, char in enumerate(alphabet)}
    id_to_char = np.asarray(alphabet)
    data = np.fromiter((char_to_id[c] for c in text), dtype=np.int32)
    split = int(0.9 * len(data))
    train, validation = data[:split], data[split:]
    if len(alphabet) < 2 or len(train) <= args.sequence_length + 1:
        raise ValueError("input.txt is too small to train")

    rng = np.random.default_rng(args.seed)
    model = NumpyCharRNN(len(alphabet), args.hidden_size, args.seed)
    print(f"NumPy-only character RNN | {len(text):,} chars | vocab {len(alphabet)} | {args.hidden_size:,} hidden units", flush=True)
    print(f"Training {args.steps} steps on CPU; sequence length={args.sequence_length}", flush=True)
    started = time.time()
    for step in range(1, args.steps + 1):
        start = int(rng.integers(0, len(train) - args.sequence_length - 1))
        x = train[start:start + args.sequence_length]
        y = train[start + 1:start + args.sequence_length + 1]
        loss, grads = model.loss_and_gradients(x, y)
        grad_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if grad_norm > 5.0:
            for grad in grads.values():
                grad *= 5.0 / grad_norm
        model.update(grads)

        if step == 1 or step % 100 == 0 or step == args.steps:
            val_start = int(rng.integers(0, len(validation) - args.sequence_length - 1))
            val_loss, _ = model.loss_and_gradients(
                validation[val_start:val_start + args.sequence_length],
                validation[val_start + 1:val_start + args.sequence_length + 1],
            )
            elapsed = time.time() - started
            print(f"step {step:4d}/{args.steps} | train loss {loss:.4f} | val loss {val_loss:.4f} | {elapsed:.1f}s", flush=True)

    generated = model.generate(char_to_id.get("R", 0), 600, rng)
    sample = "".join(id_to_char[generated])
    out_dir = root / "runs"
    out_dir.mkdir(exist_ok=True)
    checkpoint = out_dir / "numpy-char-rnn.npz"
    np.savez_compressed(checkpoint, **model.p, alphabet=id_to_char, step=args.steps)
    print(f"\nSample from trained model:\n{sample}")
    print(f"Checkpoint saved: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
