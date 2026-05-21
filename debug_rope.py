import torch

def debug_rope():
    # 简单测试用例
    d_model = 4
    max_seq_len = 1
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.float32)  # [a, b, c, d]
    
    print("=" * 80)
    print("原始输入 x =", x)
    print("=" * 80)
    
    # ===== 计算频率 =====
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_model, 2, dtype=torch.float32) / d_model))
    print(f"inv_freq = {inv_freq}")  # [ω0, ω1]
    
    # ===== 计算角度 =====
    position = torch.arange(0, max_seq_len, dtype=torch.float32)
    angles = position.unsqueeze(1) * inv_freq.unsqueeze(0)
    print(f"angles = {angles}")  # [mθ0, mθ1]
    
    cos_val = torch.cos(angles)
    sin_val = torch.sin(angles)
    print(f"cos_val = {cos_val}")
    print(f"sin_val = {sin_val}")
    
    # ===== 构造旋转矩阵 =====
    rope_matrix = torch.zeros(d_model, d_model, dtype=torch.float32)
    for j in range(d_model // 2):
        idx = j * 2
        c = cos_val[0, j]
        s = sin_val[0, j]
        rope_matrix[idx, idx] = c
        rope_matrix[idx, idx + 1] = -s
        rope_matrix[idx + 1, idx] = s
        rope_matrix[idx + 1, idx + 1] = c
    print(f"\n旋转矩阵 R =\n{rope_matrix}")
    
    # ===== 方法1: 右乘矩阵 =====
    x_rot_right = x @ rope_matrix  # [1, d] @ [d, d] = [1, d]
    print(f"\n方法1 (右乘): x @ R = {x_rot_right}")
    
    # ===== 方法2: 左乘矩阵 =====
    x_rot_left = rope_matrix @ x.T  # [d, d] @ [d, 1] = [d, 1]
    print(f"方法2 (左乘): R @ x.T = {x_rot_left.T}")
    
    # ===== 方法3: 高效公式 =====
    x1, x2 = x[..., ::2], x[..., 1::2]
    print(f"\nx1 (偶数索引) = {x1}")
    print(f"x2 (奇数索引) = {x2}")
    
    # 尝试不同的 rotated_half 构造方式
    print("\n--- 尝试各种 rotated_half 构造 ---")
    
    # 方案1: cat([-x2, x1])
    rotated_half1 = torch.cat([-x2, x1], dim=-1)
    cos_full1 = cos_val.repeat_interleave(2, dim=-1)
    sin_full1 = sin_val.repeat_interleave(2, dim=-1)
    result1 = x * cos_full1 + rotated_half1 * sin_full1
    print(f"方案1 (cat([-x2, x1])): {result1}")
    
    # 方案2: stack后flatten
    rotated_half2 = torch.stack([-x2, x1], dim=-1).flatten(start_dim=-2)
    result2 = x * cos_full1 + rotated_half2 * sin_full1
    print(f"方案2 (stack后flatten): {result2}")
    
    # 方案3: 逐对处理
    result3 = torch.zeros_like(x)
    cos_pair = cos_val[0]
    sin_pair = sin_val[0]
    result3[0, 0::2] = x1[0] * cos_pair - x2[0] * sin_pair
    result3[0, 1::2] = x2[0] * cos_pair + x1[0] * sin_pair
    print(f"方案3 (逐对处理): {result3}")
    
    print("\n--- 结论 ---")
    print(f"方法1 (右乘)结果: {x_rot_right}")
    print(f"方案3 (逐对)结果: {result3}")
    print(f"两者是否一致? {torch.allclose(x_rot_right, result3)}")

if __name__ == "__main__":
    debug_rope()
