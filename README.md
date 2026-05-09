# Mini Transformer Reproduction

This project is a simple reproduction of the Transformer architecture proposed in the paper:

"Attention Is All You Need"

The project is implemented using PyTorch and includes:

Multi-Head Attention
Positional Encoding
Feed Forward Network
Transformer Block
Simple Training Loop



# Project Structure

mini-transformer-reproduction
├── model/

│ ├── attention.py

│ ├── positional_encoding.py

│ ├── feed_forward.py

│ └── transformer_block.py

│

├── train.py

├── README.md

└── venv


# Environment

Python 3.10
PyTorch

Install dependencies:

pip install torch torchvision torchaudio numpy matplotlib tqdm


# Run

python train.py


# Example Output

Epoch 1, Loss: 0.6912

Epoch 2, Loss: 0.6766

Epoch 3, Loss: 0.6526

......

# Paper

Attention Is All You Need


# Author

Transformer reproduction project using PyTorch.