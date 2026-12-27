# Character-Level LSTM Text Generation (PyTorch)

Character-level text generation model using a multi-layer LSTM trained on *Alice's Adventures in Wonderland*.

## Features

- Text loading, Project Gutenberg metadata removal, lowercase + punctuation cleanup
- Character-level vocabulary (`char_to_int` / `int_to_char`)
- Sequence batching with configurable `seq_length` and overlapping `step_size`
- 2-layer `CharLSTM` (hidden_dim=400, dropout=0.1) with one-hot inputs
- Training loop with Adam + CrossEntropyLoss (`best_model.pth` saved per epoch)
- Autoregressive text generation with temperature sampling

## Dataset

*Alice's Adventures in Wonderland* by Lewis Carroll (Project Gutenberg ebook #11):
- Page: https://www.gutenberg.org/ebooks/11
- Direct TXT: https://www.gutenberg.org/files/11/11-0.txt
- Included as `alice.txt` (~170 KB).

## Run

```bash
pip install -r requirements.txt
jupyter notebook ex4.ipynb