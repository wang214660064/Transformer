import torch
import torch.nn as nn
import argparse

from models import Transformer
from data import Vocab, Tokenizer, create_dataloader, get_demo_data
from training import train, load_weights
from inference import infer
from utils import ResultAnalyzer


def main():
    """
    Transformer模型训练和推理的主入口
    
    支持两种模式：
    1. 训练模式：训练Transformer模型
    2. 推理模式：使用训练好的模型进行翻译
    
    使用命令行参数控制各种配置。
    """
    
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Transformer Training and Inference')
    
    # 模式选择
    parser.add_argument('--mode', type=str, default='infer', 
                        choices=['train', 'infer'], 
                        help='Mode: train or infer')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100, 
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, 
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, 
                        help='Learning rate')
    
    # 模型参数
    parser.add_argument('--d_model', type=int, default=512, 
                        help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=8, 
                        help='Number of attention heads')
    parser.add_argument('--d_ff', type=int, default=2048, 
                        help='Feed forward dimension')
    parser.add_argument('--n_layers', type=int, default=6, 
                        help='Number of encoder/decoder layers')
    parser.add_argument('--max_len', type=int, default=50, 
                        help='Max sequence length')
    
    # 训练配置
    parser.add_argument('--freeze_enc', action='store_true', 
                        help='Freeze encoder during training')
    parser.add_argument('--freeze_dec', action='store_true', 
                        help='Freeze decoder during training')
    parser.add_argument('--resume', action='store_true', 
                        help='Resume training from checkpoint')
    parser.add_argument('--checkpoint', type=str, default='transformer_checkpoint.pth', 
                        help='Checkpoint path')
    
    # 推理配置
    parser.add_argument('--infer_method', type=str, default='greedy', 
                        choices=['greedy', 'beam_search'], 
                        help='Inference method')
    
    # 设备配置
    parser.add_argument('--device', type=str, default='cpu', 
                        choices=['cpu', 'cuda'], 
                        help='Device')
    
    # 解析参数
    args = parser.parse_args()
    
    # 创建词表和分词器
    # 这里源语言和目标语言使用相同的词表（字符级）
    src_vocab = Vocab()
    tgt_vocab = Vocab()
    src_tokenizer = Tokenizer(src_vocab)
    tgt_tokenizer = Tokenizer(tgt_vocab)
    
    # 创建Transformer模型
    model = Transformer(
        src_vocab_size=src_vocab.size,
        tgt_vocab_size=tgt_vocab.size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_layers=args.n_layers
    )
    
    # 设置设备
    device = torch.device(args.device)
    
    # 训练模式
    if args.mode == 'train':
        print("Starting training...")
        
        # 获取演示数据（英法语翻译）
        src_texts, tgt_texts = get_demo_data()
        
        # 创建数据加载器
        dataloader = create_dataloader(
            src_texts, tgt_texts, 
            src_tokenizer, tgt_tokenizer, 
            batch_size=args.batch_size, 
            max_len=args.max_len
        )
        
        # 定义损失函数（CrossEntropyLoss）
        # ignore_index: 忽略padding位置的损失
        criterion = nn.CrossEntropyLoss(ignore_index=src_vocab.pad_idx)
        
        # 定义优化器（Adam）
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        
        # 开始训练
        train(
            model, dataloader, criterion, optimizer, args.epochs, device,
            checkpoint_path=args.checkpoint,
            freeze_enc=args.freeze_enc,
            freeze_dec=args.freeze_dec,
            resume=args.resume
        )
    
    # 推理模式
    elif args.mode == 'infer':
        print("Starting inference...")
        
        # 加载训练好的权重
        load_weights(model, args.checkpoint)
        
        # 测试文本（英语句子）
        test_texts = [
            "Hello, how are you?",
            "What is your name?",
            "I love machine learning."
        ]
        
        # 创建结果分析器
        analyzer = ResultAnalyzer()
        
        print("\nRunning inference...\n")
        
        # 对每个测试文本进行翻译
        for src_text in test_texts:
            # 调用推理函数
            pred = infer(
                model, src_text, src_tokenizer, tgt_tokenizer, 
                method=args.infer_method, 
                device=device
            )
            
            # 打印结果
            print(f"Source: {src_text}")
            print(f"Prediction: {pred}")
            print()
            
            # 添加到结果分析器
            analyzer.add_result(src_text, None, pred)
        
        # 打印统计信息
        analyzer.print_results()


if __name__ == '__main__':
    main()