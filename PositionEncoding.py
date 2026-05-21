# -*- coding: utf-8 -*-
'''
@Author  :wangxuan
@Time   :2026/5/16 19:08
'''

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np


class SinusoidalPositionEncoding(nn.Module):
    """
    正弦波位置编码 (Sinusoidal Position Encoding)

    这是Transformer原始论文中提出的位置编码方法。
    通过不同频率的正弦余弦函数来编码位置信息。

    公式：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    其中：
        - pos: 位置索引 (0, 1, 2, ...)
        - i: 维度索引 (0, 1, 2, ...)
        - d_model: 位置编码的总维度数
    """
    def __init__(self, d_model=128, max_seq_len=1000, dropout=0.1):
        """
        初始化正弦波位置编码器

        参数:
            d_model: 位置编码的维度数（必须与模型维度一致）
            max_seq_len: 支持的最大序列长度
            dropout: Dropout概率，用于防止过拟合
        """
        super().__init__()
        self.d_model = d_model          # 模型维度
        self.max_seq_len = max_seq_len  # 最大序列长度
        self.dropout = nn.Dropout(p=dropout)  # Dropout层

        # 创建位置编码矩阵，形状为 [max_seq_len, d_model]
        # 初始化为全0，后续填充正弦余弦值
        pe = torch.zeros(max_seq_len, d_model)

        # 生成位置索引: [0, 1, 2, ..., max_seq_len-1]
        # unsqueeze(1) 变为 [max_seq_len, 1]，便于后续广播运算
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)

        # 计算频率缩放因子
        # torch.arange(0, d_model, 2) 生成 [0, 2, 4, ..., d_model-2]
        # 对应公式中的 2i, 2i+1, ...
        # exp(-log(10000) * 2i / d_model) = 1 / 10000^(2i/d_model)
        # 这里利用指数对数恒等式: a^(bc) = exp(b * ln(a))
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )

        # 填充位置编码矩阵
        # position * div_term: [max_seq_len, 1] * [d_model/2] = [max_seq_len, d_model/2]
        # 偶数维度(0,2,4,...)使用sin函数
        pe[:, 0::2] = torch.sin(position * div_term)
        # 奇数维度(1,3,5,...)使用cos函数
        pe[:, 1::2] = torch.cos(position * div_term)

        # 添加批次维度: [max_seq_len, d_model] -> [1, max_seq_len, d_model]
        # 便于后续与词嵌入相加（词嵌入通常是 [batch_size, seq_len, d_model]）
        self.pe = pe.unsqueeze(0)

    def visualize_pe(self):
        """
        可视化正弦波位置编码

        生成4个子图：
        1. 位置编码热力图 - 展示整个编码矩阵
        2. 前10个维度的编码值曲线 - 展示不同维度的振荡模式
        3. 不同频率维度的对比 - 低频vs高频的变化速度
        4. 余弦相似度 - 展示位置编码的距离特性
        """
        # squeeze(0) 移除批次维度: [1, max_seq_len, d_model] -> [max_seq_len, d_model]
        pe = self.pe.squeeze(0).numpy()

        # 设置matplotlib的全局参数
        plt.rcParams['font.size'] = 12
        plt.rcParams['figure.figsize'] = (20, 10)
        plt.suptitle('Sinusoidal Position Encoding')    

        # 子图1: 位置编码热力图
        # 纵轴是位置索引，横轴是维度索引，颜色是编码值
        plt.subplot(2, 2, 1)
        plt.title('Positional Encoding Heatmap(dim=128,max_seq_len=1000)')
        plt.imshow(pe, cmap='viridis', aspect='auto')  # viridis是一种感知均匀的配色
        plt.colorbar(label='Encoding Value')
        plt.xlabel('Dimension Index')
        plt.ylabel('Position Index')

        # 子图2: 前10个维度的编码值随位置变化
        # 不同的维度有不同的振荡频率
        plt.subplot(2, 2, 2)
        positions = np.arange(0, 200)  # 只展示前200个位置
        for dim in range(10):  # 展示前10个维度
            plt.plot(positions, pe[positions, dim], label=f'Dim {dim}')
        plt.title('PE value for first 10 dimensions (0-200 positions)')
        plt.xlabel('Position')
        plt.ylabel('PE Value')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 图例放在右侧
        plt.grid(True, alpha=0.3)

        # 子图3: 不同频率维度的对比
        # dim 0: 最低频率，变化最慢（周期最长）
        # dim 64: 中等频率
        # dim 127: 最高频率，变化最快（周期最短）
        plt.subplot(2, 2, 3)
        positions = np.arange(0, 1000)  # 展示全部1000个位置
        plt.plot(positions, pe[positions, 0], label='Dim 0 (low frequency)')
        plt.plot(positions, pe[positions, 64], label='Dim 64 (middle frequency)')
        plt.plot(positions, pe[positions, 127], label='Dim 127 (high frequency)')
        plt.title('PE value for different dimensions frequencies (0-1000 positions)')
        plt.xlabel('Position')
        plt.ylabel('PE Value')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 子图4: 位置0与其他位置的余弦相似度
        # 衡量不同位置编码之间的相关性
        plt.subplot(2, 2, 4)
        pos_0 = pe[0:1, :]  # 位置0的编码: [1, d_model]
        # 计算位置0与所有位置的余弦相似度
        similarities = np.dot(pe, pos_0.T) / (
            np.linalg.norm(pe, axis=1, keepdims=True) * np.linalg.norm(pos_0)
        )
        plt.plot(np.arange(0, 1000), similarities, color='red', alpha=0.7)
        plt.title('Cosine Similarity between position 0 and other positions')
        plt.xlabel('Position')
        plt.ylabel('Similarity')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('./P6_Transformer/sinusoidal_position_encoding.png')



class RotaryPositionEncoding(nn.Module):
    """
    旋转位置编码 (Rotary Position Embedding, RoPE)

    RoPE是由苏剑林等人提出的一种位置编码方法，通过旋转操作来融入位置信息。
    与Sinusoidal PE的加性方式不同，RoPE使用旋转矩阵乘法。

    核心思想：
        将位置信息编码为旋转角度，对query和key向量进行旋转操作。
        每个位置的向量会旋转一个与其位置成比例的角度。

    公式：
        对于位置m的2维子向量 [x_2i, x_2i+1]：
        RoPE([x_2i, x_2i+1], m) = [x_2i, x_2i+1] * R(m, θ_i)

        其中旋转矩阵 R(m, θ_i) = [[cos(m*θ_i), -sin(m*θ_i)],
                                [sin(m*θ_i),  cos(m*θ_i)]]

        角度 θ_i = 1 / 10000^(2i/d_model)

    优势：
        1. 天然具有远程衰减特性 - 位置越远，内积越小
        2. 可逆性 - 旋转不改变向量长度
        3. 高效计算 - 可通过简单运算替代矩阵乘法
    """
    def __init__(self, d_model=4, max_seq_len=4, dropout=0.1):
        """
        初始化旋转位置编码器

        参数:
            d_model: 模型维度（必须为偶数，因为需要成对处理）
            max_seq_len: 最大序列长度
            dropout: Dropout概率
        """
        super().__init__()
        self.d_model = d_model          # 模型维度
        self.max_seq_len = max_seq_len  # 最大序列长度
        self.dropout = nn.Dropout(p=dropout)  # Dropout层
        self.rope_matrixs = self.compute_rope_full_matrix()

    def compute_rope_full_matrix(self):
        """
        方法1: 构造完整的旋转矩阵（显式版本）

        为每个位置构造一个 d_model x d_model 的稀疏旋转矩阵。
        矩阵由多个2x2的旋转块组成，对应不同的频率。

        返回:
            rope_matrixs: [max_seq_len, d_model, d_model]
                          位置i的旋转矩阵

        示例 (d_model=4):
            位置 i 的旋转矩阵结构:
            ┌                                    ┐
            │ cos(θ₀)  -sin(θ₀)    0       0     │
            │ sin(θ₀)   cos(θ₀)    0       0     │
            │   0         0     cos(θ₁) -sin(θ₁) │
            │   0         0     sin(θ₁)  cos(θ₁) │
            └                                    ┘
        """
        # 检查维度必须为偶数，因为维度需要成对处理 (2i, 2i+1)
        if self.d_model % 2 != 0:
            raise ValueError(f"d_model={self.d_model} must be even")

        # ===== 步骤1: 计算频率倒数 (inv_freq) =====
        # torch.arange(0, d_model, 2) 生成 [0, 2, 4, ..., d_model-2]
        # 这对应公式中的维度对索引 i = 0, 1, 2, ..., d_model/2 - 1
        #
        # 频率公式: θ_i = 1 / 10000^(2i/d_model)
        # 取倒数得到: 1/θ_i = 10000^(2i/d_model)
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.d_model, 2, dtype=torch.float32) / self.d_model)
        )

        # ===== 步骤2: 生成位置索引并计算角度 =====
        # position: [0, 1, 2, ..., max_seq_len-1]
        position = torch.arange(0, self.max_seq_len, dtype=torch.float32)
        #
        # angles[i, j] = position[i] * inv_freq[j]
        # 表示位置i在第j个维度对上的旋转角度
        # 形状: [max_seq_len, 1] * [d_model/2] -> [max_seq_len, d_model/2]
        angles = position.unsqueeze(1) * inv_freq.unsqueeze(0)

        # ===== 步骤3: 构造旋转矩阵 =====
        # 初始化为零矩阵
        rope_matrixs = torch.zeros(
            self.max_seq_len, self.d_model, self.d_model, dtype=torch.float32
        )

        # 遍历每个位置
        for i in range(self.max_seq_len):
            # 遍历每个2维子空间 (2i, 2i+1)
            for j in range(self.d_model // 2):
                idx = j * 2  # 维度对起始索引: 0, 2, 4, ...

                # 计算当前角度的正弦余弦值
                cos_val = torch.cos(angles[i, j])  # cos(m * θ_j)
                sin_val = torch.sin(angles[i, j])  # sin(m * θ_j)

                # 填充2x2旋转块:
                # [cos(θ)  -sin(θ)]
                # [sin(θ)   cos(θ)]
                rope_matrixs[i, idx, idx]      = cos_val
                rope_matrixs[i, idx, idx + 1]  = -sin_val
                rope_matrixs[i, idx + 1, idx]  = sin_val
                rope_matrixs[i, idx + 1, idx + 1] = cos_val


        return rope_matrixs

    def compute_rope(self):
        """
        方法2: 高效计算RoPE（无需矩阵乘法）

        利用旋转矩阵的数学性质，直接通过向量运算实现RoPE。
        避免了构造大型稀疏矩阵，提升计算效率。

        数学推导：
            对于2维向量 [x1, x2] 旋转角度θ:
            [x'1]   [cos(θ)  -sin(θ)] [x1]   x1*cos(θ) - x2*sin(θ)
            [x'2] = [sin(θ)   cos(θ)] [x2] = x2*cos(θ) + x1*sin(θ)

            令 x_even = [x0, x2, x4, ...] (偶数索引)
               x_odd  = [x1, x3, x5, ...] (奇数索引)

            则旋转后:
                x'_even = x_even * cos(θ) - x_odd * sin(θ)
                x'_odd  = x_odd * cos(θ) + x_even * sin(θ)

            可以写成:
                rotated_half = [-x_odd, x_even]
                result = x * cos(θ) + rotated_half * sin(θ)

        返回:
            cos_val: [max_seq_len, d_model] 每个位置每个维度的cos值
            sin_val: [max_seq_len, d_model] 每个位置每个维度的sin值
        """
        # 检查维度必须为偶数
        if self.d_model % 2 != 0:
            raise ValueError(f"d_model={self.d_model} must be even")

        # ===== 步骤1: 计算频率倒数 =====
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.d_model, 2, dtype=torch.float32) / self.d_model)
        )

        # ===== 步骤2: 计算角度 =====
        position = torch.arange(0, self.max_seq_len, dtype=torch.float32)
        angles = position.unsqueeze(1) * inv_freq.unsqueeze(0)

        # ===== 步骤3: 扩展cos/sin值到所有维度 =====
        # torch.cos(angles): [max_seq_len, d_model/2]
        # repeat_interleave(2, dim=-1): 在最后一维重复2次
        # 结果: [max_seq_len, d_model/2] -> [max_seq_len, d_model]
        #
        # 示例: 如果 angles = [[cos(θ₀), cos(θ₁)]]
        #       repeat_interleave(2, dim=-1) 后:
        #       [[cos(θ₀), cos(θ₀), cos(θ₁), cos(θ₁)]]
        cos_val = torch.cos(angles).repeat_interleave(2, dim=-1)
        sin_val = torch.sin(angles).repeat_interleave(2, dim=-1)

        return cos_val, sin_val

    def test(self):
        """
        测试函数：验证两种RoPE计算方法的一致性

        方法1: 使用完整旋转矩阵通过矩阵乘法实现
        方法2: 使用推导公式通过向量运算实现

        两种方法在数学上应该完全等价
        """
        # ===== 生成完整的旋转矩阵 =====
        full_rope_matrices = self.compute_rope_full_matrix()
        print('===' * 20)
        print(f'full_rope_matrices: \n{full_rope_matrices}')
        print('===' * 20)

        # 打印每个位置的旋转矩阵（稀疏形式）
        for i in range(self.max_seq_len):
            print(f"\n位置{i}的{self.d_model}×{self.d_model}旋转矩阵（含大量0）:")
            print(full_rope_matrices[i])
            print('===' * 20)

        # ===== 生成随机测试向量 =====
        # 模拟一个批次的token embeddings
        # torch.manual_seed(42)
        x = torch.randn(self.max_seq_len, self.d_model)

        # ===== 方法1: 矩阵乘法 =====
        # x: [max_seq_len, d_model]
        # unsqueeze(2): [max_seq_len, d_model, 1] - 把x作为列向量
        # full_rope_matrices: [max_seq_len, d_model, d_model]
        # bmm结果: [max_seq_len, d_model, 1]
        # squeeze: [max_seq_len, d_model]
        x_rot_full = torch.bmm(full_rope_matrices, x.unsqueeze(2)).squeeze(2)

        # ===== 方法2: 高效公式 =====
        # 分离奇偶维度
        # x1 (偶数索引): [x0, x2, x4, ...]
        # x2 (奇数索引): [x1, x3, x5, ...]
        x1, x2 = x[..., ::2], x[..., 1::2]

        # 构造旋转后的半向量
        # 使用stack交错排列: [-x1, x0, -x3, x2, ...]
        # 这样才能正确实现左乘旋转矩阵的效果:
        # x'[2i]   = x[2i] * cosθ - x[2i+1] * sinθ
        # x'[2i+1] = x[2i+1] * cosθ + x[2i] * sinθ
        rotated_half = torch.stack([-x2, x1], dim=-1).flatten(start_dim=-2)

        # 获取cos和sin值
        cos_val, sin_val = self.compute_rope()

        # 应用旋转公式: x * cos + rotated_half * sin
        # 对于偶数维度 i: x[i]*cos - x[i+1]*sin
        # 对于奇数维度 i: x[i]*sin + x[i-1]*cos
        x_rot_optim = x * cos_val + rotated_half * sin_val

        # ===== 验证两种方法结果是否一致 =====
        print('==' * 20)
        print("验证两种方法结果是否一致:")
        print(f"最大误差: {torch.max(torch.abs(x_rot_full - x_rot_optim)):.6f}")
        print("（误差接近0说明两种形式等价）")

    def visualize_pe(self):
        """
        可视化旋转位置编码

        生成4个子图：
        1. 位置编码热力图 - 展示角度的余弦值矩阵
        2. 前10个维度的编码值曲线 - 展示不同维度的振荡模式
        3. 不同频率维度的对比 - 低频vs高频的变化速度
        4. 余弦相似度 - 展示位置编码的距离特性
        """
        # 如果 rope_matrixs 尚未初始化，则先计算
        if self.rope_matrixs is None:
            self.compute_rope_full_matrix()

        # 从旋转矩阵中提取对角线元素作为可视化数据
        # 对角线包含 cos(theta) 值，代表各维度的位置编码
        # rope_matrixs: [max_seq_len, d_model, d_model] -> pe: [max_seq_len, d_model]
        pe = np.diagonal(self.rope_matrixs.numpy(), axis1=1, axis2=2)

        # 设置matplotlib的全局参数
        plt.rcParams['font.size'] = 12
        plt.rcParams['figure.figsize'] = (20, 10)
        plt.suptitle('Rotary Position Encoding')

        # 子图1: 位置编码热力图
        # 纵轴是位置索引，横轴是维度索引，颜色是编码值
        plt.subplot(2, 2, 1)
        plt.title('Positional Encoding Heatmap(dim=128,max_seq_len=1000)')
        plt.imshow(pe, cmap='viridis', aspect='auto')  # viridis是一种感知均匀的配色
        plt.colorbar(label='Encoding Value')
        plt.xlabel('Dimension Index')
        plt.ylabel('Position Index')

        # 子图2: 前10个维度的编码值随位置变化
        # 不同的维度有不同的振荡频率
        plt.subplot(2, 2, 2)
        positions = np.arange(0, 200)  # 只展示前200个位置
        for dim in range(10):  # 展示前10个维度
            plt.plot(positions, pe[positions, dim], label=f'Dim {dim}')
        plt.title('PE value for first 10 dimensions (0-200 positions)')
        plt.xlabel('Position')
        plt.ylabel('PE Value')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 图例放在右侧
        plt.grid(True, alpha=0.3)

        # 子图3: 不同频率维度的对比
        # dim 0: 最低频率，变化最慢（周期最长）
        # dim 64: 中等频率
        # dim 127: 最高频率，变化最快（周期最短）
        plt.subplot(2, 2, 3)
        positions = np.arange(0, 1000)  # 展示全部1000个位置
        plt.plot(positions, pe[positions, 0], label='Dim 0 (low frequency)')
        plt.plot(positions, pe[positions, 64], label='Dim 64 (middle frequency)')
        plt.plot(positions, pe[positions, 127], label='Dim 127 (high frequency)')
        plt.title('PE value for different dimensions frequencies (0-1000 positions)')
        plt.xlabel('Position')
        plt.ylabel('PE Value')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 子图4: 位置0与其他位置的余弦相似度
        # 衡量不同位置编码之间的相关性
        plt.subplot(2, 2, 4)
        pos_0 = pe[0:1, :]  # 位置0的编码: [1, d_model]
        # 计算位置0与所有位置的余弦相似度
        similarities = np.dot(pe, pos_0.T) / (
            np.linalg.norm(pe, axis=1, keepdims=True) * np.linalg.norm(pos_0)
        )
        plt.plot(np.arange(0, 1000), similarities, color='red', alpha=0.7)
        plt.title('Cosine Similarity between position 0 and other positions')
        plt.xlabel('Position')
        plt.ylabel('Similarity')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('./P6_Transformer/rotary_position_encoding.png')


if __name__ == '__main__':
    # ===== 测试正弦波位置编码 =====
    print("=" * 50)
    print("测试 Sinusoidal Position Encoding")
    print("=" * 50)
    sinusoidal_pe = SinusoidalPositionEncoding(d_model=128, max_seq_len=1000)
    sinusoidal_pe.visualize_pe()

    # ===== 测试旋转位置编码 =====
    print("\n" + "=" * 50)
    print("测试 Rotary Position Encoding")
    print("=" * 50)
    rotary_pe = RotaryPositionEncoding(d_model=128, max_seq_len=1000)
    rotary_pe.test()
    rotary_pe.visualize_pe()
