# Transformer 模型架构详解（RoPE版本）

## 一、概述

本项目实现了基于 **RoPE（Rotary Position Embedding）** 的 Transformer 架构。RoPE是一种相对位置编码方法，通过旋转矩阵将位置信息融入注意力计算，相比传统的正弦位置编码具有更好的相对位置感知能力和序列外推能力。

## 二、整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Transformer 模型 (RoPE)                           │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Encoder    │    │   Encoder    │    │   Encoder    │                  │
│  │    Layer 1   │ →  │    Layer 2   │ →  │    Layer 6   │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│         │                           │                                       │
│         ▼                           ▼                                       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Decoder    │    │   Decoder    │    │   Decoder    │                  │
│  │    Layer 1   │ →  │    Layer 2   │ →  │    Layer 6   │ →  Output       │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 核心组件

| 组件 | 作用 | 数量 |
|------|------|------|
| Embedding | 将token转换为向量表示 | 2 (src/tgt) |
| **RoPE** | **旋转位置编码（融入注意力计算）** | **每个注意力层** |
| Multi-Head Attention | 多头自注意力机制 | 3 per layer |
| Position-Wise Feed Forward | 位置前馈网络 | 1 per layer |
| Layer Normalization | 层归一化 | 2 per encoder layer, 3 per decoder layer |
| Encoder Layer | 编码器层 | 6 |
| Decoder Layer | 解码器层 | 6 |

### 2.2 超参数配置

| 参数 | 符号 | 默认值 | 说明 |
|------|------|--------|------|
| 模型维度 | d_model | 512 | 输入/输出向量维度 |
| 注意力头数 | n_heads | 8 | 多头注意力的头数 |
| 前馈维度 | d_ff | 2048 | 前馈网络隐藏层维度 |
| 层数 | n_layers | 6 | Encoder/Decoder层数 |
| dropout | dropout | 0.1 | dropout概率 |
| **RoPE基数** | **rope_base** | **10000.0** | **旋转角度基数** |
| **最大序列长度** | **max_len** | **5000** | **RoPE支持的最大长度** |

## 三、RoPE 旋转位置编码

### 3.1 RoPE 核心思想

RoPE（Rotary Position Embedding）通过旋转矩阵将位置信息编码到注意力计算中：

```
传统位置编码：x' = x + PE(pos)     # 加法融合
RoPE位置编码：x' = rotate(x, pos)  # 乘法融合（旋转）
```

### 3.2 RoPE 数学公式

对于位置 `m` 的token，其第 `i` 对维度的旋转角度为：

```
θ_i = m × base^(-2i/d)
```

旋转操作（将向量两两配对应用旋转矩阵）：

```
┌ x_{2i}'   ┐   ┌ cos(θ_i)  -sin(θ_i) ┐ ┌ x_{2i}   ┐
│           │ = │                     │ │          │
└ x_{2i+1}' ┘   └ sin(θ_i)   cos(θ_i) ┘ └ x_{2i+1} ┘
```

### 3.3 RoPE 实现流程

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          RoPE 计算流程                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. 预计算频率                                                               │
│     inv_freq = 1 / (base^(2i/d_k))                                         │
│                                                                             │
│  2. 计算旋转角度                                                             │
│     θ = position × inv_freq                                                │
│                                                                             │
│  3. 预计算 cos 和 sin 值                                                    │
│     cos_cached = cos(θ)                                                    │
│     sin_cached = sin(θ)                                                    │
│                                                                             │
│  4. 应用旋转（在注意力计算前）                                               │
│     x_rotated = [x1*cos - x2*sin, x2*cos + x1*sin]                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.4 RoPE vs 正弦位置编码

| 特性 | 正弦位置编码 | RoPE |
|------|-------------|------|
| 融合方式 | 加法（x + PE） | 乘法（旋转） |
| 应用位置 | 嵌入层后 | 注意力计算前 |
| 位置类型 | 绝对位置 | 相对位置 |
| 序列外推 | 有限 | 更好的外推能力 |
| 计算效率 | O(1) 查表 | O(1) 查表 |

### 3.5 RoPE 的相对位置性质

RoPE 最重要的性质是：两个token之间的注意力分数只依赖于它们的相对位置差。

```
证明：
设位置 m 的向量为 x_m，位置 n 的向量为 x_n

应用 RoPE 后：
q_m = R_m × x_m  （R_m 是位置 m 的旋转矩阵）
k_n = R_n × x_n

点积：
q_m · k_n = (R_m × x_m) · (R_n × x_n)
         = x_m · (R_m^T × R_n × x_n)
         = x_m · (R_{n-m} × x_n)    # 旋转矩阵的性质

结论：点积只依赖于相对位置 (n-m)
```

## 四、编码器结构 (Encoder)

### 4.1 编码器整体结构

```
Encoder Input → Embedding → Dropout → [Encoder Layer × 6] → Encoder Output
                                    ↑
                            RoPE在注意力层中应用
```

### 4.2 Embedding 层

将离散的token索引转换为连续的向量表示：

```python
e = embedding(x) × √(d_model)
```

### 4.3 Encoder Layer 内部结构

```
┌─────────────────────────────────────────────────────────────┐
│                   Encoder Layer (with RoPE)                 │
├─────────────────────────────────────────────────────────────┤
│  Input                                                     │
│    │                                                       │
│    ▼                                                       │
│  ┌───────────────┐                                         │
│  │ Multi-Head    │  ┌─────────────────────────────────┐   │
│  │ Self-Attention│  │ 1. 线性投影 Q, K, V             │   │
│  │  (with RoPE)  │  │ 2. 分割多头                      │   │
│  └──────┬────────┘  │ 3. 对 Q, K 应用 RoPE ←── 关键！│   │
│         │           │ 4. 计算注意力                    │   │
│         ▼           │ 5. 拼接输出                      │   │
│  ┌───────────────┐  └─────────────────────────────────┘   │
│  │   Add & Norm  │    LayerNorm(x + Dropout(Attention))   │
│  └──────┬────────┘                                         │
│         │                                                   │
│         ▼                                                   │
│  ┌───────────────┐                                         │
│  │Position-Wise  │                                         │
│  │ Feed Forward  │                                         │
│  └──────┬────────┘                                         │
│         │                                                   │
│         ▼                                                   │
│  ┌───────────────┐    LayerNorm(x + Dropout(FFN))          │
│  │   Add & Norm  │                                         │
│  └──────┬────────┘                                         │
│         │                                                   │
│         ▼                                                   │
│  Output                                                    │
└─────────────────────────────────────────────────────────────┘
```

## 五、解码器结构 (Decoder)

### 5.1 解码器整体结构

```
Decoder Input → Embedding → Dropout → [Decoder Layer × 6] → Linear → Output
                                    ↑
                            RoPE在注意力层中应用
```

### 5.2 Decoder Layer 内部结构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       Decoder Layer (with RoPE)                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  Input                                                                     │
│    │                                                                       │
│    ▼                                                                       │
│  ┌───────────────┐                                                        │
│  │ Multi-Head    │  Masked Self-Attention (Q,K,V都来自Decoder)            │
│  │ Self-Attention│  → 对 Q, K 应用 RoPE                                   │
│  │  (with RoPE)  │                                                        │
│  └──────┬────────┘                                                        │
│         │                                                                 │
│         ▼                                                                 │
│  ┌───────────────┐    LayerNorm(x + Dropout(Self-Attention))              │
│  │   Add & Norm  │                                                        │
│  └──────┬────────┘                                                        │
│         │                                                                 │
│         ▼                                                                 │
│  ┌───────────────┐                                                        │
│  │ Multi-Head    │  Cross-Attention (Q来自Decoder, K/V来自Encoder)        │
│  │Cross-Attention│  → 对 Q, K 应用 RoPE                                   │
│  │  (with RoPE)  │                                                        │
│  └──────┬────────┘                                                        │
│         │                                                                 │
│         ▼                                                                 │
│  ┌───────────────┐    LayerNorm(x + Dropout(Cross-Attention))             │
│  │   Add & Norm  │                                                        │
│  └──────┬────────┘                                                        │
│         │                                                                 │
│         ▼                                                                 │
│  ┌───────────────┐                                                        │
│  │Position-Wise  │                                                        │
│  │ Feed Forward  │                                                        │
│  └──────┬────────┘                                                        │
│         │                                                                 │
│         ▼                                                                 │
│  ┌───────────────┐    LayerNorm(x + Dropout(FFN))                          │
│  │   Add & Norm  │                                                        │
│  └──────┬────────┘                                                        │
│         │                                                                 │
│         ▼                                                                 │
│  Output                                                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 六、RoPE 在注意力中的集成

### 6.1 Multi-Head Attention with RoPE

```python
def forward(q, k, v, mask=None):
    # Step 1: 线性投影
    q = W_q(q)
    k = W_k(k)
    v = W_v(v)
    
    # Step 2: 分割多头
    q = split_heads(q)  # [batch, n_heads, seq_len, d_k]
    k = split_heads(k)
    v = split_heads(v)
    
    # Step 3: 应用 RoPE（关键步骤！）
    # 只对 Q 和 K 应用 RoPE，V 不需要
    q = rope(q, seq_len)
    k = rope(k, seq_len)
    
    # Step 4: 计算注意力
    output = attention(q, k, v, mask)
    
    # Step 5: 拼接和输出投影
    output = concat_heads(output)
    output = W_o(output)
    
    return output
```

### 6.2 为什么 V 不需要 RoPE？

```
注意力计算：Attention = softmax(Q × K^T) × V

位置信息通过 Q × K^T 的点积传递：
- Q 和 K 应用 RoPE 后，点积包含相对位置信息
- V 只是被加权求和，不需要位置编码
- 最终输出已经包含了位置信息
```

## 七、核心机制详解

### 7.1 Scaled Dot-Product Attention

```python
scores = Q × K^T / √(d_k)
attn_weights = softmax(scores)
output = attn_weights × V
```

### 7.2 Position-Wise Feed Forward Network

```python
FFN(x) = max(0, x × W1 + b1) × W2 + b2
```

### 7.3 残差连接与层归一化

```python
# 残差连接
output = x + layer(x)

# 层归一化
LayerNorm(x) = γ × (x - μ) / σ + β
```

## 八、训练与推理

### 8.1 训练过程

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        # 前向传播（RoPE 自动在注意力层应用）
        output = model(src, tgt_input)
        
        # 计算损失
        loss = criterion(output, tgt_output)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### 8.2 推理过程（贪婪解码）

```python
def greedy_decode(model, src, max_len):
    enc_output = model.encoder(src)
    
    tgt = [bos_token]
    for _ in range(max_len):
        output = model.decoder(tgt, enc_output)
        next_token = output.argmax(-1)[:, -1]
        tgt.append(next_token)
        
        if next_token == eos_token:
            break
    
    return tgt
```

## 九、代码模块结构

```
P6_Transformer/
├── main.py                    # 主入口（训练/推理命令行接口）
├── models/                    # 模型核心模块
│   ├── __init__.py
│   └── model.py               # Transformer架构实现（含RoPE）
├── data/                      # 数据处理模块
│   ├── __init__.py
│   ├── data.py                # Vocab和Tokenizer实现
│   └── dataloader.py          # 数据集和数据加载器
├── training/                  # 训练模块
│   ├── __init__.py
│   └── train.py               # 训练逻辑（冻结/加载权重）
├── inference/                 # 推理模块
│   ├── __init__.py
│   └── inference.py           # 推理逻辑（贪婪/Beam Search）
└── utils/                     # 工具模块
    ├── __init__.py
    └── result.py              # 结果分析工具
```

## 十、RoPE 的优势总结

### 10.1 相比正弦位置编码

| 方面 | 正弦位置编码 | RoPE |
|------|-------------|------|
| 位置感知 | 绝对位置 | 相对位置 |
| 外推能力 | 有限 | 更好 |
| 长序列处理 | 受限于训练长度 | 可处理更长序列 |
| 计算复杂度 | O(1) | O(1) |

### 10.2 RoPE 在现代 LLM 中的应用

RoPE 已被广泛应用于现代大语言模型：

- **LLaMA**：Meta 的大语言模型
- **GPT-NeoX**：EleutherAI 的开源模型
- **PaLM**：Google 的大语言模型
- **ChatGLM**：清华大学的对话模型

### 10.3 RoPE 的数学优雅性

```
RoPE 的旋转矩阵具有以下性质：
1. 正交性：R^T × R = I
2. 可加性：R_m × R_n = R_{m+n}
3. 相对性：R_m^T × R_n = R_{n-m}

这些性质使得 RoPE 能够优雅地编码相对位置信息。
```

## 十一、总结

本项目的 Transformer 实现：

1. **标准架构**：6层Encoder + 6层Decoder
2. **RoPE位置编码**：替代传统正弦位置编码
3. **相对位置感知**：更好的位置信息编码
4. **序列外推能力**：支持比训练时更长的序列
5. **模块化设计**：清晰的代码结构和详细注释