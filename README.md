# AI project quick tour

I unpacked `build-nanogpt-master.zip` into [`build-nanogpt-master/`](build-nanogpt-master/).

## What this is

A from-scratch, educational reproduction of GPT-2 (nanoGPT), not a ready-made chat app. The main implementation is [`train_gpt2.py`](build-nanogpt-master/train_gpt2.py): it defines the GPT transformer, loads GPT-2 weights, and contains the training loop. The notebook [`play.ipynb`](build-nanogpt-master/play.ipynb) walks through GPT-2 generation and the model’s internals. `input.txt` is a small Shakespeare text sample; it is not the large training corpus.

## See text generation quickly

The shortest demo is the notebook's Hugging Face GPT-2 example (cells 0–6). With Python and Jupyter installed:

```bash
cd build-nanogpt-master
python -m pip install torch transformers jupyter
jupyter notebook play.ipynb
```

Run cells 0–6 in order. The first run downloads the GPT-2 model weights (roughly 500 MB), so it needs internet access and may take longer than five minutes on a slow connection. CPU is sufficient for that pipeline example; a GPU is not required.

## Start a quick NumPy-only training run

[`train_tiny_shakespeare.py`](build-nanogpt-master/train_tiny_shakespeare.py) trains a small character-level recurrent neural language model on the bundled Shakespeare text. It uses NumPy only—no PyTorch, CUDA, or GPU—and saves a checkpoint under `build-nanogpt-master/runs/`:

```bash
python -m pip install numpy
cd build-nanogpt-master
python train_tiny_shakespeare.py --steps 800
```

To train on your own UTF-8 text file instead, pass `--data /path/to/your-corpus.txt`. The model starts from random weights each time; this is retraining, not fine-tuning the saved checkpoint.

## Code-corpus experiment

A filtered, MIT-licensed Python source corpus is in `BOXZ_DATA/programming/python/training/thealgorithms-python/`. It has 1,566 non-test source files; the original ZIP, license and file-hash manifest are preserved. The 5,000-step NumPy experiment used it like this:

```bash
python build-nanogpt-master/train_tiny_shakespeare.py \
  --steps 5000 --sequence-length 96 --hidden-size 128 \
  --data BOXZ_DATA/programming/python/training/thealgorithms-python/python-code-corpus.txt \
  --prompt $'# Python source:\n' --generate-chars 6000 \
  --checkpoint build-nanogpt-master/runs/numpy-python-code-rnn.npz \
  --sample-output build-nanogpt-master/runs/python-code-sample.txt
```

The sample is 142 lines but fails Python syntax parsing at line 2. I did not execute it. This is a limited character-prediction experiment, not a successful 100-line code generator.

This is a tiny RNN learning demo, not a NumPy port of the Transformer or the full 124M-parameter GPT-2 training. The Shakespeare checkpoint completed 2,000 steps (200-window average loss: 2.16 train / 2.21 held-out). I also collected the MIT-licensed TheAlgorithms/Python source corpus (1,566 non-test files) and ran a 5,000-step, 68,683-parameter code experiment. Its 200-window average loss was 1.94 train / 2.02 held-out; the sampled 142-line output failed Python syntax parsing at line 2. No generated or downloaded code was executed. HumanEval remains evaluation-only and was not used for training. This demonstrates the limit: the tiny character RNN can imitate character patterns, but it does not reliably produce a valid 100-line program or understand instructions. The original `train_gpt2.py` remains the upstream PyTorch implementation and expects prepared FineWeb token shards plus substantial compute; those data files are not included in this archive.

For a quick source tour, open `train_gpt2.py` and start at `GPTConfig`, `GPT`, then the training loop near the bottom. The bundled upstream notes are in [`build-nanogpt-master/README.md`](build-nanogpt-master/README.md).
