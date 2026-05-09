import torch
import torch.nn as nn

from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward

#创建类
class TransformerBlock(nn.Module):
    def __init__(self,
                 d_model,
                 num_heads,
                 hidden_dim):
        super().__init__()
#创建Attention
        self.attention = MultiHeadAttention(
            d_model,
            num_heads
        )
#创建FeedForward
        self.feed_forward = FeedForward(
            d_model,
            hidden_dim
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):

        attention_out = self.attention(x, x, x)

        x = self.norm1(x + attention_out)

        ff_out = self.feed_forward(x)

        x = self.norm2(x + ff_out)

        return x