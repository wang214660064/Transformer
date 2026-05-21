import re


class Vocab:
    """
    词表类：管理token到索引的映射
    
    本实现采用字符级词表（character-level vocabulary），适用于小型实验和学习目的。
    对于实际NLP任务，通常会使用子词级（subword-level）词表如BPE、SentencePiece等。
    
    特殊标记说明：
    - <pad>: 填充标记，用于对齐不同长度的序列
    - <unk>: 未知标记，用于处理不在词表中的token
    - <bos>: 序列开始标记（Begin of Sequence）
    - <eos>: 序列结束标记（End of Sequence）
    """
    
    def __init__(self):
        """初始化词表，添加特殊标记和基础字符"""
        # 定义特殊标记
        self.pad_token = '<pad>'   # 填充标记
        self.unk_token = '<unk>'   # 未知标记
        self.bos_token = '<bos>'   # 序列开始标记
        self.eos_token = '<eos>'   # 序列结束标记
        
        # 特殊标记列表
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
        # token到索引的映射
        self.token_to_idx = {}
        
        # 索引到token的映射
        self.idx_to_token = {}
        
        # 构建词表
        self._build_vocab()
    
    def _build_vocab(self):
        """
        构建词表：添加特殊标记和基础字符
        
        词表包含：
        1. 4个特殊标记：<pad>, <unk>, <bos>, <eos>
        2. 26个小写字母：a-z
        3. 26个大写字母：A-Z
        4. 10个数字：0-9
        5. 32个标点符号
        6. 4个空白字符：空格、制表符、换行符、回车符
        
        总词表大小：4 + 26 + 26 + 10 + 32 + 4 = 102
        """
        # 添加特殊标记
        for idx, token in enumerate(self.special_tokens):
            self.token_to_idx[token] = idx
            self.idx_to_token[idx] = token
        
        # 定义基础字符集
        self.base_chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        self.numbers = '0123456789'
        self.punctuation = '!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
        self.whitespace = ' \t\n\r'
        
        # 添加基础字符到词表
        for char in self.base_chars + self.numbers + self.punctuation + self.whitespace:
            idx = len(self.token_to_idx)
            self.token_to_idx[char] = idx
            self.idx_to_token[idx] = char
    
    @property
    def size(self):
        """返回词表大小"""
        return len(self.token_to_idx)
    
    @property
    def pad_idx(self):
        """返回填充标记的索引"""
        return self.token_to_idx[self.pad_token]
    
    @property
    def unk_idx(self):
        """返回未知标记的索引"""
        return self.token_to_idx[self.unk_token]
    
    @property
    def bos_idx(self):
        """返回序列开始标记的索引"""
        return self.token_to_idx[self.bos_token]
    
    @property
    def eos_idx(self):
        """返回序列结束标记的索引"""
        return self.token_to_idx[self.eos_token]
    
    def tokenize(self, text):
        """
        将文本转换为token序列（字符级）
        
        Args:
            text: 输入文本
        
        Returns:
            token列表，以<bos>开头，以<eos>结尾
        """
        tokens = []
        
        # 添加序列开始标记
        tokens.append(self.bos_token)
        
        # 逐字符处理
        i = 0
        while i < len(text):
            # 如果字符在词表中，直接添加
            if text[i] in self.token_to_idx:
                tokens.append(text[i])
            else:
                # 否则添加未知标记
                tokens.append(self.unk_token)
            i += 1
        
        # 添加序列结束标记
        tokens.append(self.eos_token)
        
        return tokens
    
    def encode(self, text):
        """
        将文本编码为索引序列
        
        Args:
            text: 输入文本
        
        Returns:
            索引列表
        """
        # 首先tokenize
        tokens = self.tokenize(text)
        
        # 然后转换为索引
        return [self.token_to_idx.get(token, self.unk_idx) for token in tokens]
    
    def decode(self, indices):
        """
        将索引序列解码为文本
        
        Args:
            indices: 索引列表
        
        Returns:
            解码后的文本
        """
        tokens = []
        
        for idx in indices:
            # 获取token
            token = self.idx_to_token.get(idx, self.unk_token)
            
            # 如果遇到结束标记，停止解码
            if token == self.eos_token:
                break
            
            # 跳过特殊标记（除了unk）
            if token not in [self.bos_token, self.pad_token]:
                tokens.append(token)
        
        # 拼接token为文本
        return ''.join(tokens)


class Tokenizer:
    """
    分词器类：封装Vocab，提供更便捷的编码/解码接口
    
    主要功能：
    1. 单个文本的编码/解码
    2. 批量文本的编码/解码
    3. 序列填充和截断
    """
    
    def __init__(self, vocab):
        """
        Args:
            vocab: Vocab对象
        """
        self.vocab = vocab
    
    def encode(self, text):
        """
        编码单个文本
        
        Args:
            text: 输入文本
        
        Returns:
            索引列表
        """
        return self.vocab.encode(text)
    
    def decode(self, indices):
        """
        解码单个索引序列
        
        Args:
            indices: 索引列表
        
        Returns:
            解码后的文本
        """
        return self.vocab.decode(indices)
    
    def batch_encode(self, texts, max_len=None, padding=True):
        """
        批量编码文本
        
        Args:
            texts: 文本列表
            max_len: 最大序列长度（超过截断，不足填充）
            padding: 是否填充到max_len
        
        Returns:
            编码后的索引矩阵，形状 [batch_size, max_len]
        """
        # 逐个编码
        encoded = [self.encode(text) for text in texts]
        
        # 如果没有指定max_len，使用最长序列的长度
        if max_len is None:
            max_len = max(len(seq) for seq in encoded)
        
        # 处理填充和截断
        if padding:
            padded = []
            for seq in encoded:
                if len(seq) < max_len:
                    # 不足max_len，填充pad标记
                    seq = seq + [self.vocab.pad_idx] * (max_len - len(seq))
                else:
                    # 超过max_len，截断
                    seq = seq[:max_len]
                padded.append(seq)
            return padded
        
        return encoded
    
    def batch_decode(self, batch_indices):
        """
        批量解码索引序列
        
        Args:
            batch_indices: 索引矩阵，形状 [batch_size, seq_len]
        
        Returns:
            解码后的文本列表
        """
        return [self.decode(indices) for indices in batch_indices]