import torch
import torch.nn as nn
import math


class Embedding(nn.Module):
    """
    词嵌入层：将离散的token索引转换为连续的向量表示
    
    论文要点：
    - Embedding的输出需要乘以 sqrt(d_model)，目的是：
      1. 当与位置编码相加时保持相似的量级
      2. 位置编码的范围在 [-1, 1]，乘以sqrt(d_model)后嵌入向量的方差也约为d_model
      3. 这样两者相加时不会互相淹没
    
    注意：使用RoPE时，不需要乘以sqrt(d_model)，因为RoPE不通过相加融入位置信息
    """
    
    def __init__(self, vocab_size, d_model):
        """
        Args:
            vocab_size: 词表大小
            d_model: 嵌入向量维度（模型维度）
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)  # 可学习的嵌入矩阵
        self.d_model = d_model  # 保存模型维度供forward使用
    
    def forward(self, x):
        """
        Args:
            x: 输入的token索引序列，形状 [batch_size, seq_len]
        
        Returns:
            嵌入向量，形状 [batch_size, seq_len, d_model]
        """
        return self.embedding(x) * math.sqrt(self.d_model)


class RotaryPositionEmbedding(nn.Module):
    """
    旋转位置编码（RoPE）：通过旋转矩阵将位置信息融入注意力计算
    
    RoPE的核心思想：
    1. 将向量分成若干对，每对应用一个旋转矩阵
    2. 旋转角度与位置相关，位置越大旋转角度越大
    3. 通过旋转操作，使得两个token之间的相对位置信息能够被编码
    
    数学公式：
    - 对于位置m的token，其第i对维度的旋转角度为：θ_i = m * base^(-2i/d)
    - 旋转操作：
      [x_{2i}']   [cos(θ_i)  -sin(θ_i)] [x_{2i}]
      [x_{2i+1}'] = [sin(θ_i)   cos(θ_i)] [x_{2i+1}]
    
    RoPE的优势：
    1. 相对位置感知：通过点积性质，RoPE使得模型能够感知token之间的相对位置
    2. 序列长度外推：可以处理比训练时更长的序列
    3. 计算高效：可以预计算并缓存旋转角度
    
    应用位置：
    - RoPE应用在注意力计算中的Q和K上，而不是在输入嵌入后直接相加
    """
    
    def __init__(self, d_k, max_len=5000, base=10000.0):
        """
        Args:
            d_k: 每个注意力头的维度（必须为偶数）
            max_len: 最大序列长度
            base: 旋转角度的基数（类似正弦位置编码的base）
        """
        super().__init__()
        
        assert d_k % 2 == 0, "d_k必须为偶数"
        
        self.d_k = d_k
        self.max_len = max_len
        self.base = base
        
        # 预计算旋转角度的频率
        # inv_freq = 1 / (base^(2i/d_k))，其中i = 0, 1, ..., d_k/2-1
        inv_freq = 1.0 / (base ** (torch.arange(0, d_k, 2).float() / d_k))
        self.register_buffer('inv_freq', inv_freq)
        
        # 预计算并缓存旋转角度的cos和sin值
        self._build_cache(max_len)
    
    def _build_cache(self, seq_len):
        """
        预计算并缓存旋转角度的cos和sin值
        
        Args:
            seq_len: 序列长度
        """
        # 生成位置索引 [seq_len]
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        
        # 计算旋转角度：freqs = position × inv_freq
        # 形状：[seq_len, d_k/2]
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        
        # 将频率复制一份，用于旋转操作
        # 形状：[seq_len, d_k]
        emb = torch.cat([freqs, freqs], dim=-1)
        
        # 缓存cos和sin值
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())
    
    def forward(self, x, seq_len=None):
        """
        对输入张量应用旋转位置编码
        
        Args:
            x: 输入张量，形状 [batch_size, n_heads, seq_len, d_k]
            seq_len: 序列长度（如果超过缓存长度，需要重新计算）
        
        Returns:
            应用RoPE后的张量，形状不变
        """
        # 获取序列长度
        if seq_len is None:
            seq_len = x.size(2)
        
        # 如果序列长度超过缓存，重新计算
        if seq_len > self.cos_cached.size(0):
            self._build_cache(seq_len)
        
        # 获取对应位置的cos和sin值
        # 形状：[seq_len, d_k]
        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]
        
        # 应用旋转
        return self._apply_rotary_emb(x, cos, sin)
    
    def _apply_rotary_emb(self, x, cos, sin):
        """
        应用旋转位置编码的核心操作
        
        将输入向量分成两半，分别应用旋转：
        x_rotated = [x1*cos - x2*sin, x2*cos + x1*sin]
        
        Args:
            x: 输入张量，形状 [batch_size, n_heads, seq_len, d_k]
            cos: cos值，形状 [seq_len, d_k]
            sin: sin值，形状 [seq_len, d_k]
        
        Returns:
            旋转后的张量，形状不变
        """
        # 将x分成两半
        # x1: [batch_size, n_heads, seq_len, d_k/2]
        # x2: [batch_size, n_heads, seq_len, d_k/2]
        x1 = x[..., :x.size(-1) // 2]
        x2 = x[..., x.size(-1) // 2:]
        
        # 调整cos和sin的形状以便广播
        # [seq_len, d_k] -> [1, 1, seq_len, d_k]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        
        # 同样分成两半
        cos1 = cos[..., :cos.size(-1) // 2]
        cos2 = cos[..., cos.size(-1) // 2:]
        sin1 = sin[..., :sin.size(-1) // 2]
        sin2 = sin[..., sin.size(-1) // 2:]
        
        # 应用旋转
        # [x1*cos - x2*sin, x2*cos + x1*sin]
        rotated_x1 = x1 * cos1 - x2 * sin1
        rotated_x2 = x2 * cos2 + x1 * sin2
        
        # 拼接结果
        return torch.cat([rotated_x1, rotated_x2], dim=-1)


class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力：注意力机制的核心实现
    
    计算公式：
    Attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V
    
    为什么要缩放？
    - 当d_k较大时，Q×K^T的数值会很大
    - 这会导致softmax的输出趋近于one-hot分布
    - 梯度会变得非常小（梯度消失问题）
    - 除以sqrt(d_k)可以将分数归一化到合适的范围
    """
    
    def __init__(self, d_k):
        """
        Args:
            d_k: 每个注意力头的维度
        """
        super().__init__()
        self.d_k = d_k  # 每个头的维度
    
    def forward(self, q, k, v, mask=None):
        """
        Args:
            q: 查询向量，形状 [batch_size, n_heads, seq_len_q, d_k]
            k: 键向量，形状 [batch_size, n_heads, seq_len_k, d_k]
            v: 值向量，形状 [batch_size, n_heads, seq_len_v, d_k]
            mask: 掩码矩阵，形状 [seq_len_q, seq_len_k] 或广播兼容的形状
        
        Returns:
            output: 注意力输出，形状 [batch_size, n_heads, seq_len_q, d_k]
            attn_weights: 注意力权重，形状 [batch_size, n_heads, seq_len_q, seq_len_k]
        """
        # 计算注意力分数: Q × K^T / sqrt(d_k)
        # [batch_size, n_heads, seq_len_q, d_k] × [batch_size, n_heads, d_k, seq_len_k]
        # = [batch_size, n_heads, seq_len_q, seq_len_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 应用掩码（如果提供）
        # mask为0的位置表示需要被遮挡（填充位置或未来位置）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)  # 遮挡位置设为负无穷
        
        # 计算注意力权重（softmax归一化）
        attn_weights = torch.softmax(scores, dim=-1)
        
        # 计算输出: 注意力权重 × V
        output = torch.matmul(attn_weights, v)
        
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制：将输入投影到多个子空间并行计算注意力
    
    论文要点：
    - 将Q、K、V通过不同的线性层投影到h个子空间
    - 每个子空间独立计算注意力
    - 将所有头的输出拼接后再投影
    
    多头的作用：
    1. 每个头学习不同类型的注意力模式
    2. 捕捉不同层次的依赖关系
    3. 提高模型的表达能力和泛化能力
    
    RoPE集成：
    - 在计算注意力前，对Q和K应用旋转位置编码
    - V不应用RoPE，因为位置信息通过Q和K的点积传递
    """
    
    def __init__(self, d_model, n_heads, max_len=5000, base=10000.0):
        """
        Args:
            d_model: 模型维度（必须能被n_heads整除）
            n_heads: 注意力头数
            max_len: RoPE最大序列长度
            base: RoPE旋转角度基数
        """
        super().__init__()
        # 确保d_model能被n_heads整除
        assert d_model % n_heads == 0, "d_model必须能被n_heads整除"
        
        self.d_model = d_model      # 模型维度
        self.n_heads = n_heads      # 注意力头数
        self.d_k = d_model // n_heads  # 每个头的维度
        
        # 定义四个线性层：Q、K、V的投影和输出投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        # 初始化缩放点积注意力
        self.attention = ScaledDotProductAttention(self.d_k)
        
        # 初始化旋转位置编码（RoPE）
        self.rope = RotaryPositionEmbedding(self.d_k, max_len=max_len, base=base)
    
    def split_heads(self, x):
        """
        将输入张量分割成多个头
        
        Args:
            x: 输入张量，形状 [batch_size, seq_len, d_model]
        
        Returns:
            分割后的张量，形状 [batch_size, n_heads, seq_len, d_k]
        """
        batch_size = x.size(0)
        # [batch_size, seq_len, d_model] -> [batch_size, seq_len, n_heads, d_k]
        # -> [batch_size, n_heads, seq_len, d_k]
        return x.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
    
    def forward(self, q, k, v, mask=None):
        """
        Args:
            q: 查询向量，形状 [batch_size, seq_len_q, d_model]
            k: 键向量，形状 [batch_size, seq_len_k, d_model]
            v: 值向量，形状 [batch_size, seq_len_v, d_model]
            mask: 掩码矩阵
        
        Returns:
            output: 多头注意力输出，形状 [batch_size, seq_len_q, d_model]
            attn_weights: 注意力权重，形状 [batch_size, n_heads, seq_len_q, seq_len_k]
        """
        batch_size = q.size(0)
        seq_len_q = q.size(1)
        seq_len_k = k.size(1)
        
        # Step 1: 线性投影
        q = self.W_q(q)  # [batch_size, seq_len_q, d_model]
        k = self.W_k(k)  # [batch_size, seq_len_k, d_model]
        v = self.W_v(v)  # [batch_size, seq_len_v, d_model]
        
        # Step 2: 分割多头
        q = self.split_heads(q)  # [batch_size, n_heads, seq_len_q, d_k]
        k = self.split_heads(k)  # [batch_size, n_heads, seq_len_k, d_k]
        v = self.split_heads(v)  # [batch_size, n_heads, seq_len_v, d_k]
        
        # Step 3: 应用旋转位置编码（RoPE）
        # 只对Q和K应用RoPE，V不需要
        q = self.rope(q, seq_len_q)
        k = self.rope(k, seq_len_k)
        
        # Step 4: 并行计算注意力
        output, attn_weights = self.attention(q, k, v, mask)
        
        # Step 5: 拼接输出
        # [batch_size, n_heads, seq_len_q, d_k] -> [batch_size, seq_len_q, n_heads, d_k]
        # -> [batch_size, seq_len_q, d_model]
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Step 6: 最终投影
        output = self.W_o(output)
        
        return output, attn_weights


class PositionWiseFeedForward(nn.Module):
    """
    位置前馈网络：对每个位置独立应用相同的两层全连接网络
    
    公式：FFN(x) = max(0, x × W1 + b1) × W2 + b2
    
    设计要点：
    1. 输入输出维度均为d_model
    2. 中间层维度为d_ff（通常是d_model的4倍）
    3. 使用ReLU激活函数
    4. 每个位置独立计算，不依赖其他位置的信息
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Args:
            d_model: 输入/输出维度
            d_ff: 中间层维度
            dropout: dropout概率
        """
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)   # 第一层线性变换
        self.fc2 = nn.Linear(d_ff, d_model)   # 第二层线性变换
        self.dropout = nn.Dropout(dropout)    # dropout层
        self.relu = nn.ReLU()                 # ReLU激活函数
    
    def forward(self, x):
        """
        Args:
            x: 输入张量，形状 [batch_size, seq_len, d_model]
        
        Returns:
            输出张量，形状 [batch_size, seq_len, d_model]
        """
        # 第一层线性变换 -> ReLU -> dropout -> 第二层线性变换
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


class EncoderLayer(nn.Module):
    """
    编码器层：Transformer编码器的基本单元
    
    结构：
    Input -> Multi-Head Self-Attention -> Add & Norm -> Feed Forward -> Add & Norm -> Output
    
    每个编码器层包含两个子层：
    1. 多头自注意力层（处理输入序列内部的依赖关系）
    2. 前馈网络层（对每个位置进行非线性变换）
    
    每个子层都配有残差连接和层归一化。
    """
    
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, max_len=5000, rope_base=10000.0):
        """
        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            d_ff: 前馈网络中间层维度
            dropout: dropout概率
            max_len: RoPE最大序列长度
            rope_base: RoPE旋转角度基数
        """
        super().__init__()
        
        # 多头自注意力层（使用RoPE）
        self.self_attn = MultiHeadAttention(d_model, n_heads, max_len=max_len, base=rope_base)
        
        # 前馈网络层
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        
        # 层归一化（Post-Norm结构）
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # dropout层（应用在残差连接之前）
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: 输入序列，形状 [batch_size, seq_len, d_model]
            mask: 掩码矩阵（用于遮挡padding位置）
        
        Returns:
            输出序列，形状 [batch_size, seq_len, d_model]
        """
        # 子层1：多头自注意力
        # 残差连接: x + Dropout(Self-Attention(x))
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 子层2：前馈网络
        # 残差连接: x + Dropout(FFN(x))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        return x


class DecoderLayer(nn.Module):
    """
    解码器层：Transformer解码器的基本单元
    
    结构：
    Input -> Masked Multi-Head Self-Attention -> Add & Norm
        -> Multi-Head Cross-Attention -> Add & Norm
        -> Feed Forward -> Add & Norm -> Output
    
    每个解码器层包含三个子层：
    1. 掩码多头自注意力层（防止看到未来的token）
    2. 多头交叉注意力层（Q来自Decoder，K/V来自Encoder）
    3. 前馈网络层
    
    注意：交叉注意力中，Q来自解码器（需要RoPE），K/V来自编码器（也需要RoPE）
    """
    
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, max_len=5000, rope_base=10000.0):
        """
        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            d_ff: 前馈网络中间层维度
            dropout: dropout概率
            max_len: RoPE最大序列长度
            rope_base: RoPE旋转角度基数
        """
        super().__init__()
        
        # 掩码多头自注意力（解码器自注意力，使用RoPE）
        self.self_attn = MultiHeadAttention(d_model, n_heads, max_len=max_len, base=rope_base)
        
        # 多头交叉注意力（关注编码器输出，使用RoPE）
        self.cross_attn = MultiHeadAttention(d_model, n_heads, max_len=max_len, base=rope_base)
        
        # 前馈网络层
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        
        # 三个层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # 三个dropout层
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: 解码器输入序列，形状 [batch_size, tgt_seq_len, d_model]
            enc_output: 编码器输出序列，形状 [batch_size, src_seq_len, d_model]
            src_mask: 源序列掩码（遮挡padding位置）
            tgt_mask: 目标序列掩码（遮挡padding和未来位置）
        
        Returns:
            输出序列，形状 [batch_size, tgt_seq_len, d_model]
        """
        # 子层1：掩码多头自注意力
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 子层2：多头交叉注意力
        # Q来自解码器，K/V来自编码器
        cross_attn_output, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # 子层3：前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x


class Encoder(nn.Module):
    """
    编码器：由多个编码器层堆叠而成
    
    流程：
    Input Tokens -> Embedding -> Dropout -> [Encoder Layer × n_layers] -> Output
    
    注意：使用RoPE时，不需要在嵌入后添加位置编码
    RoPE在注意力计算时动态应用
    
    默认使用6层编码器（论文配置）。
    """
    
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers=6, dropout=0.1, 
                 max_len=5000, rope_base=10000.0):
        """
        Args:
            vocab_size: 源语言词表大小
            d_model: 模型维度
            n_heads: 注意力头数
            d_ff: 前馈网络中间层维度
            n_layers: 编码器层数（默认6层）
            dropout: dropout概率
            max_len: RoPE最大序列长度
            rope_base: RoPE旋转角度基数
        """
        super().__init__()
        
        # 词嵌入层
        self.embedding = Embedding(vocab_size, d_model)
        
        # dropout层（嵌入后应用）
        self.dropout = nn.Dropout(dropout)
        
        # 编码器层列表（堆叠n_layers层）
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout, max_len, rope_base) 
            for _ in range(n_layers)
        ])
    
    def forward(self, x, mask=None):
        """
        Args:
            x: 输入token序列，形状 [batch_size, seq_len]
            mask: 掩码矩阵
        
        Returns:
            编码器输出，形状 [batch_size, seq_len, d_model]
        """
        # Step 1: 词嵌入
        x = self.embedding(x)  # [batch_size, seq_len, d_model]
        
        # Step 2: 应用dropout（RoPE在注意力层中应用，这里不需要位置编码）
        x = self.dropout(x)
        
        # Step 3: 逐层传递
        for layer in self.layers:
            x = layer(x, mask)
        
        return x


class Decoder(nn.Module):
    """
    解码器：由多个解码器层堆叠而成，最后接线性层输出词表概率
    
    流程：
    Input Tokens -> Embedding -> Dropout -> [Decoder Layer × n_layers] -> Linear -> Output
    
    注意：使用RoPE时，不需要在嵌入后添加位置编码
    RoPE在注意力计算时动态应用
    
    默认使用6层解码器（论文配置）。
    """
    
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers=6, dropout=0.1,
                 max_len=5000, rope_base=10000.0):
        """
        Args:
            vocab_size: 目标语言词表大小
            d_model: 模型维度
            n_heads: 注意力头数
            d_ff: 前馈网络中间层维度
            n_layers: 解码器层数（默认6层）
            dropout: dropout概率
            max_len: RoPE最大序列长度
            rope_base: RoPE旋转角度基数
        """
        super().__init__()
        
        # 词嵌入层
        self.embedding = Embedding(vocab_size, d_model)
        
        # dropout层（嵌入后应用）
        self.dropout = nn.Dropout(dropout)
        
        # 解码器层列表（堆叠n_layers层）
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout, max_len, rope_base) 
            for _ in range(n_layers)
        ])
        
        # 最终线性层（将d_model映射到词表大小）
        self.fc = nn.Linear(d_model, vocab_size)
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: 解码器输入token序列，形状 [batch_size, tgt_seq_len]
            enc_output: 编码器输出，形状 [batch_size, src_seq_len, d_model]
            src_mask: 源序列掩码
            tgt_mask: 目标序列掩码
        
        Returns:
            预测的词表概率，形状 [batch_size, tgt_seq_len, vocab_size]
        """
        # Step 1: 词嵌入
        x = self.embedding(x)  # [batch_size, tgt_seq_len, d_model]
        
        # Step 2: 应用dropout（RoPE在注意力层中应用，这里不需要位置编码）
        x = self.dropout(x)
        
        # Step 3: 逐层传递
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        
        # Step 4: 线性层输出词表概率
        x = self.fc(x)  # [batch_size, tgt_seq_len, vocab_size]
        
        return x


class Transformer(nn.Module):
    """
    Transformer模型：整合编码器和解码器，使用RoPE位置编码
    
    论文《Attention is All You Need》的标准实现：
    - 6层编码器 + 6层解码器
    - d_model=512, n_heads=8, d_ff=2048
    - 用于机器翻译等序列到序列任务
    
    RoPE改进：
    - 使用旋转位置编码替代正弦位置编码
    - RoPE在注意力计算时动态应用，提供更好的相对位置感知能力
    - 支持更长的序列外推
    """
    
    def __init__(self, src_vocab_size, tgt_vocab_size, 
                 d_model=512, n_heads=8, d_ff=2048, n_layers=6, dropout=0.1,
                 max_len=5000, rope_base=10000.0):
        """
        Args:
            src_vocab_size: 源语言词表大小
            tgt_vocab_size: 目标语言词表大小
            d_model: 模型维度（默认512）
            n_heads: 注意力头数（默认8）
            d_ff: 前馈网络中间层维度（默认2048）
            n_layers: 编码器/解码器层数（默认6）
            dropout: dropout概率（默认0.1）
            max_len: RoPE最大序列长度（默认5000）
            rope_base: RoPE旋转角度基数（默认10000.0）
        """
        super().__init__()
        
        # 编码器
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
            dropout=dropout,
            max_len=max_len,
            rope_base=rope_base
        )
        
        # 解码器
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
            dropout=dropout,
            max_len=max_len,
            rope_base=rope_base
        )
    
    def generate_square_subsequent_mask(self, sz):
        """
        生成上三角掩码，用于解码器自注意力
        
        作用：防止解码器在生成第i个token时看到第i+1个及之后的token
        
        Args:
            sz: 序列长度
        
        Returns:
            上三角掩码，形状 [sz, sz]
        """
        # 创建单位上三角矩阵并转置（变成下三角）
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        
        # 将掩码转换为float类型，0位置设为-inf，1位置设为0.0
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        
        return mask
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Args:
            src: 源序列，形状 [batch_size, src_seq_len]
            tgt: 目标序列，形状 [batch_size, tgt_seq_len]
            src_mask: 源序列掩码
            tgt_mask: 目标序列掩码
        
        Returns:
            预测的词表概率，形状 [batch_size, tgt_seq_len, tgt_vocab_size]
        """
        # Step 1: 编码器前向传播
        enc_output = self.encoder(src, src_mask)
        
        # Step 2: 解码器前向传播
        output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        
        return output