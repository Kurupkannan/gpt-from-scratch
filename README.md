# Character-Level GPT

A small GPT-style language model implemented in PyTorch. It learns to predict text one character at a time from the Shakespeare text in `input.txt`, then generates a sample from the trained model.

## Requirements

- Python 3.9 or newer
- PyTorch

Install PyTorch using the instructions for your operating system and hardware at [pytorch.org](https://pytorch.org/get-started/locally/).

## Run

Run the script from the project directory so it can find `input.txt`:

```bash
python gpt.py
```

The script trains the model, prints training and validation loss periodically, and prints 500 generated characters when training finishes. Training can take a while, especially on a CPU.

## How it works

- Builds a character vocabulary from the input text.
- Uses 90% of the text for training and 10% for validation.
- Trains a decoder-only transformer with masked self-attention.
- Samples new characters from the trained model.

The main training settings, including batch size, context length, model size, and number of steps, are defined near the top of `gpt.py`.

## Project files

- `gpt.py` - model, training loop, and text generation.
- `input.txt` - Shakespeare text used as the training corpus.
