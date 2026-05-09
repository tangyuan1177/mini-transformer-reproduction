import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module): #初始化，定义“多头注意层”，是神经网络模块
    def __init__(self, d_model, num_heads): #两个最关键参数
        super().__init__()

        assert d_model % num_heads == 0 #每个head维度一样，必须要能整除

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
# 生成Q K V
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None): #开始计算
        batch_size = q.shape[0]

        Q = self.q_linear(q)
        K = self.k_linear(k)
        V = self.v_linear(v)
#计算相关性
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention = torch.softmax(scores, dim=-1)
# 聚合信息
        out = torch.matmul(attention, V)

        out = out.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        out = self.fc_out(out)

        return out