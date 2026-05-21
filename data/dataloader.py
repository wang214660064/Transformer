import torch
from torch.utils.data import Dataset, DataLoader


class TranslationDataset(Dataset):
    """
    翻译数据集类：用于处理源语言到目标语言的翻译数据
    
    该类继承自PyTorch的Dataset，提供了自定义的数据加载逻辑。
    每个样本包含源序列、目标序列及其长度信息。
    """
    
    def __init__(self, src_texts, tgt_texts, src_tokenizer, tgt_tokenizer, max_len=50):
        """
        Args:
            src_texts: 源语言文本列表
            tgt_texts: 目标语言文本列表
            src_tokenizer: 源语言分词器
            tgt_tokenizer: 目标语言分词器
            max_len: 最大序列长度（超过截断，不足填充）
        """
        self.src_texts = src_texts          # 源语言文本
        self.tgt_texts = tgt_texts          # 目标语言文本
        self.src_tokenizer = src_tokenizer  # 源语言分词器
        self.tgt_tokenizer = tgt_tokenizer  # 目标语言分词器
        self.max_len = max_len              # 最大序列长度
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.src_texts)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            字典，包含：
            - src: 编码后的源序列（已填充）
            - tgt: 编码后的目标序列（已填充）
            - src_len: 源序列实际长度（不含填充）
            - tgt_len: 目标序列实际长度（不含填充）
        """
        # 获取文本
        src_text = self.src_texts[idx]
        tgt_text = self.tgt_texts[idx]
        
        # 编码
        src_encoded = self.src_tokenizer.encode(src_text)
        tgt_encoded = self.tgt_tokenizer.encode(tgt_text)
        
        # 截断过长的序列
        if len(src_encoded) > self.max_len:
            src_encoded = src_encoded[:self.max_len]
        if len(tgt_encoded) > self.max_len:
            tgt_encoded = tgt_encoded[:self.max_len]
        
        # 记录实际长度
        src_len = len(src_encoded)
        tgt_len = len(tgt_encoded)
        
        # 填充到max_len
        src_padded = src_encoded + [self.src_tokenizer.vocab.pad_idx] * (self.max_len - len(src_encoded))
        tgt_padded = tgt_encoded + [self.tgt_tokenizer.vocab.pad_idx] * (self.max_len - len(tgt_encoded))
        
        return {
            'src': torch.tensor(src_padded, dtype=torch.long),      # 源序列
            'tgt': torch.tensor(tgt_padded, dtype=torch.long),      # 目标序列
            'src_len': torch.tensor(src_len, dtype=torch.long),     # 源序列长度
            'tgt_len': torch.tensor(tgt_len, dtype=torch.long)      # 目标序列长度
        }


def create_dataloader(src_texts, tgt_texts, src_tokenizer, tgt_tokenizer, 
                      batch_size=32, max_len=50, shuffle=True):
    """
    创建数据加载器
    
    Args:
        src_texts: 源语言文本列表
        tgt_texts: 目标语言文本列表
        src_tokenizer: 源语言分词器
        tgt_tokenizer: 目标语言分词器
        batch_size: 批次大小
        max_len: 最大序列长度
        shuffle: 是否打乱数据顺序
    
    Returns:
        DataLoader对象
    """
    # 创建数据集
    dataset = TranslationDataset(src_texts, tgt_texts, src_tokenizer, tgt_tokenizer, max_len)
    
    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return dataloader


def get_demo_data():
    """
    获取演示数据（英法语翻译示例）
    
    该函数提供了一组简单的英法语翻译对，用于测试和演示。
    
    Returns:
        src_texts: 英语文本列表
        tgt_texts: 法语文本列表
    """
    src_texts = [
        "Hello, how are you?",           # 你好，你好吗？
        "What is your name?",            # 你叫什么名字？
        "I love machine learning.",      # 我喜欢机器学习。
        "The weather is nice today.",    # 今天天气很好。
        "Thank you very much.",          # 非常感谢。
        "Nice to meet you.",             # 很高兴认识你。
        "How old are you?",              # 你几岁了？
        "Where are you from?",           # 你来自哪里？
        "What time is it?",              # 现在几点了？
        "I am a student."                # 我是一名学生。
    ]
    
    tgt_texts = [
        "Bonjour, comment ça va?",               # 你好，你好吗？
        "Quel est ton nom?",                     # 你叫什么名字？
        "J'aime l'apprentissage automatique.",   # 我喜欢机器学习。
        "Le temps est beau aujourd'hui.",        # 今天天气很好。
        "Merci beaucoup.",                       # 非常感谢。
        "Ravi de vous rencontrer.",              # 很高兴认识你。
        "Quel âge as-tu?",                      # 你几岁了？
        "D'où viens-tu?",                       # 你来自哪里？
        "Quelle heure est-il?",                 # 现在几点了？
        "Je suis étudiant."                      # 我是一名学生。
    ]
    
    return src_texts, tgt_texts