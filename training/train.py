import torch
import torch.nn as nn
import os


def freeze_encoder(model):
    """
    冻结编码器的参数
    
    冻结后，编码器的参数将不会被优化器更新。
    适用于：
    1. 迁移学习：使用预训练的编码器
    2. 节省计算资源
    3. 防止编码器过拟合
    
    Args:
        model: Transformer模型
    """
    for param in model.encoder.parameters():
        param.requires_grad = False
    print("Encoder frozen")


def unfreeze_encoder(model):
    """
    解冻编码器的参数
    
    Args:
        model: Transformer模型
    """
    for param in model.encoder.parameters():
        param.requires_grad = True
    print("Encoder unfrozen")


def freeze_decoder(model):
    """
    冻结解码器的参数
    
    Args:
        model: Transformer模型
    """
    for param in model.decoder.parameters():
        param.requires_grad = False
    print("Decoder frozen")


def unfreeze_decoder(model):
    """
    解冻解码器的参数
    
    Args:
        model: Transformer模型
    """
    for param in model.decoder.parameters():
        param.requires_grad = True
    print("Decoder unfrozen")


def load_weights(model, checkpoint_path):
    """
    从检查点加载模型权重
    
    Args:
        model: Transformer模型
        checkpoint_path: 检查点文件路径
    
    Returns:
        epoch: 上次训练到的轮数
        loss: 上次的损失值
    """
    if os.path.exists(checkpoint_path):
        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        
        # 加载模型状态字典
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Weights loaded from {checkpoint_path}")
        
        # 返回上次的训练轮数和损失
        return checkpoint.get('epoch', 0), checkpoint.get('loss', float('inf'))
    else:
        print(f"No checkpoint found at {checkpoint_path}")
        return 0, float('inf')


def save_weights(model, epoch, loss, checkpoint_path):
    """
    保存模型权重到检查点
    
    Args:
        model: Transformer模型
        epoch: 当前训练轮数
        loss: 当前损失值
        checkpoint_path: 检查点文件路径
    """
    # 创建检查点字典
    checkpoint = {
        'epoch': epoch,                        # 当前训练轮数
        'model_state_dict': model.state_dict(), # 模型状态字典
        'loss': loss                           # 当前损失值
    }
    
    # 保存检查点
    torch.save(checkpoint, checkpoint_path)
    
    print(f"Weights saved to {checkpoint_path}")


def train(model, dataloader, criterion, optimizer, num_epochs, device, 
          checkpoint_path='transformer_checkpoint.pth',
          freeze_enc=False, freeze_dec=False, resume=False):
    """
    训练Transformer模型
    
    Args:
        model: Transformer模型
        dataloader: 数据加载器
        criterion: 损失函数（通常使用CrossEntropyLoss）
        optimizer: 优化器（通常使用Adam）
        num_epochs: 训练轮数
        device: 训练设备（cpu或cuda）
        checkpoint_path: 检查点保存路径
        freeze_enc: 是否冻结编码器
        freeze_dec: 是否冻结解码器
        resume: 是否从检查点恢复训练
    
    Returns:
        训练后的模型
    """
    # 将模型移动到指定设备
    model.to(device)
    
    # 根据参数冻结/解冻编码器和解码器
    if freeze_enc:
        freeze_encoder(model)
    if freeze_dec:
        freeze_decoder(model)
    
    # 初始化训练状态
    start_epoch = 0
    best_loss = float('inf')
    
    # 如果需要恢复训练，加载检查点
    if resume:
        start_epoch, best_loss = load_weights(model, checkpoint_path)
    
    # 开始训练循环
    for epoch in range(start_epoch, num_epochs):
        # 设置模型为训练模式
        model.train()
        
        # 初始化本轮损失
        total_loss = 0
        
        # 遍历数据加载器
        for batch in dataloader:
            # 获取批次数据并移动到设备
            src = batch['src'].to(device)    # 源序列 [batch_size, seq_len]
            tgt = batch['tgt'].to(device)    # 目标序列 [batch_size, seq_len]
            
            # 目标序列处理：
            # - tgt_input: 输入到解码器的序列（去掉最后一个token）
            # - tgt_output: 期望输出（去掉第一个token，即<bos>）
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # 清空梯度
            optimizer.zero_grad()
            
            # 生成目标序列的掩码（防止看到未来token）
            tgt_mask = model.generate_square_subsequent_mask(tgt_input.size(1)).to(device)
            
            # 前向传播
            output = model(src, tgt_input, tgt_mask=tgt_mask)
            
            # 计算损失
            # 将输出和目标展平为 [batch_size * seq_len, vocab_size] 和 [batch_size * seq_len]
            loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
            
            # 反向传播
            loss.backward()
            
            # 更新参数
            optimizer.step()
            
            # 累加损失
            total_loss += loss.item()
        
        # 计算平均损失
        avg_loss = total_loss / len(dataloader)
        
        # 打印训练信息
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        # 如果当前损失是最佳损失，保存检查点
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_weights(model, epoch+1, best_loss, checkpoint_path)
    
    # 训练完成
    print("Training complete")
    
    return model