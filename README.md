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

This is a tiny RNN learning demo, not a NumPy port of the Transformer or the full 124M-parameter GPT-2 training. The checked-in checkpoint has completed 2,000 steps on Shakespeare; a separate fixed evaluation over 200 random text windows measured average loss 2.16 on training text and 2.21 on held-out text. That is character-level text prediction, not instruction understanding. The researched HumanEval data is evaluation-only and was not used for training; no researched SFT corpus was downloaded in this pass. Feeding this tiny model more Shakespeare or code will not make it a capable coding chatbot. The original `train_gpt2.py` remains the upstream PyTorch implementation and expects prepared FineWeb token shards plus substantial compute; those data files are not included in this archive.

For a quick source tour, open `train_gpt2.py` and start at `GPTConfig`, `GPT`, then the training loop near the bottom. The bundled upstream notes are in [`build-nanogpt-master/README.md`](build-nanogpt-master/README.md).
