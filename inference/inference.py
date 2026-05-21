import torch


def greedy_decode(model, src, src_tokenizer, tgt_tokenizer, max_len=50, device='cpu'):
    """
    贪婪解码：每一步选择概率最大的token
    
    贪婪解码是最简单的解码策略，每一步都选择模型预测概率最大的token。
    优点：计算效率高，速度快
    缺点：可能陷入局部最优，生成的序列可能不够多样化
    
    Args:
        model: Transformer模型
        src: 源语言文本
        src_tokenizer: 源语言分词器
        tgt_tokenizer: 目标语言分词器
        max_len: 最大生成长度
        device: 推理设备
    
    Returns:
        生成的目标语言文本
    """
    # 设置模型为评估模式
    model.eval()
    model.to(device)
    
    # 编码源序列
    src_encoded = src_tokenizer.encode(src)
    src_tensor = torch.tensor(src_encoded).unsqueeze(0).to(device)  # [1, seq_len]
    
    # 编码器前向传播
    enc_output = model.encoder(src_tensor)
    
    # 初始化目标序列（以<bos>开头）
    tgt_idx = [tgt_tokenizer.vocab.bos_idx]
    
    # 循环生成token
    for _ in range(max_len):
        # 将目标序列转换为张量
        tgt_tensor = torch.tensor(tgt_idx).unsqueeze(0).to(device)
        
        # 生成掩码（防止看到未来token）
        tgt_mask = model.generate_square_subsequent_mask(len(tgt_idx)).to(device)
        
        # 解码器前向传播
        output = model.decoder(tgt_tensor, enc_output, tgt_mask=tgt_mask)
        
        # 获取最后一个token的预测
        next_token = output.argmax(-1)[:, -1].item()
        
        # 添加到目标序列
        tgt_idx.append(next_token)
        
        # 如果遇到结束标记，停止生成
        if next_token == tgt_tokenizer.vocab.eos_idx:
            break
    
    # 解码为文本
    return tgt_tokenizer.decode(tgt_idx)


def beam_search_decode(model, src, src_tokenizer, tgt_tokenizer, max_len=50, beam_size=3, device='cpu'):
    """
    Beam Search解码：维护多个候选序列
    
    Beam Search是一种启发式搜索算法，在每一步保留概率最高的beam_size个候选序列。
    相比贪婪解码，Beam Search可以找到更好的序列，但计算成本更高。
    
    Args:
        model: Transformer模型
        src: 源语言文本
        src_tokenizer: 源语言分词器
        tgt_tokenizer: 目标语言分词器
        max_len: 最大生成长度
        beam_size: Beam大小（保留的候选序列数）
        device: 推理设备
    
    Returns:
        生成的目标语言文本
    """
    # 设置模型为评估模式
    model.eval()
    model.to(device)
    
    # 编码源序列
    src_encoded = src_tokenizer.encode(src)
    src_tensor = torch.tensor(src_encoded).unsqueeze(0).to(device)  # [1, seq_len]
    
    # 编码器前向传播
    enc_output = model.encoder(src_tensor)
    
    # 初始化beam：(累积对数概率, 序列)
    beams = [(0.0, [tgt_tokenizer.vocab.bos_idx])]
    
    # 循环生成token
    for _ in range(max_len):
        new_beams = []
        
        # 对每个候选序列进行扩展
        for score, seq in beams:
            # 如果已经遇到结束标记，直接保留
            if seq[-1] == tgt_tokenizer.vocab.eos_idx:
                new_beams.append((score, seq))
                continue
            
            # 将序列转换为张量
            tgt_tensor = torch.tensor(seq).unsqueeze(0).to(device)
            
            # 生成掩码
            tgt_mask = model.generate_square_subsequent_mask(len(seq)).to(device)
            
            # 解码器前向传播
            output = model.decoder(tgt_tensor, enc_output, tgt_mask=tgt_mask)
            
            # 获取对数概率（使用log_softmax更稳定）
            log_probs = torch.log_softmax(output[:, -1], dim=-1)
            
            # 获取top-k的token
            top_k = log_probs.topk(beam_size)
            
            # 扩展候选序列
            for i in range(beam_size):
                new_score = score + top_k.values[0, i].item()
                new_seq = seq + [top_k.indices[0, i].item()]
                new_beams.append((new_score, new_seq))
        
        # 按分数排序并保留前beam_size个
        new_beams.sort(key=lambda x: -x[0])
        beams = new_beams[:beam_size]
        
        # 检查是否所有序列都已结束
        if all(seq[-1] == tgt_tokenizer.vocab.eos_idx for _, seq in beams):
            break
    
    # 选择分数最高的序列
    best_seq = max(beams, key=lambda x: x[0])[1]
    
    # 解码为文本
    return tgt_tokenizer.decode(best_seq)


def infer(model, src_text, src_tokenizer, tgt_tokenizer, method='greedy', device='cpu', **kwargs):
    """
    推理接口：统一调用不同的解码方法
    
    Args:
        model: Transformer模型
        src_text: 源语言文本
        src_tokenizer: 源语言分词器
        tgt_tokenizer: 目标语言分词器
        method: 解码方法（'greedy' 或 'beam_search'）
        device: 推理设备
        **kwargs: 其他参数（max_len, beam_size等）
    
    Returns:
        生成的目标语言文本
    
    Raises:
        ValueError: 如果指定了未知的解码方法
    """
    if method == 'greedy':
        return greedy_decode(model, src_text, src_tokenizer, tgt_tokenizer, device=device, **kwargs)
    elif method == 'beam_search':
        return beam_search_decode(model, src_text, src_tokenizer, tgt_tokenizer, device=device, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")