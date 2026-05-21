import json
import os


class ResultAnalyzer:
    """
    结果分析器：用于分析和管理模型推理结果
    
    主要功能：
    1. 存储推理结果（源文本、目标文本、预测文本）
    2. 计算准确率指标
    3. 打印和保存结果
    """
    
    def __init__(self):
        """初始化结果分析器"""
        # 存储结果列表
        # 每个元素是一个字典，包含：
        # - source: 源语言文本
        # - target: 目标语言文本（真实标签）
        # - prediction: 模型预测的文本
        # - score: 可选的置信度分数
        self.results = []
    
    def add_result(self, src_text, tgt_text, pred_text, score=None):
        """
        添加单个推理结果
        
        Args:
            src_text: 源语言文本
            tgt_text: 目标语言文本（真实标签）
            pred_text: 模型预测的文本
            score: 可选的置信度分数
        """
        self.results.append({
            'source': src_text,
            'target': tgt_text,
            'prediction': pred_text,
            'score': score
        })
    
    def calculate_accuracy(self):
        """
        计算精确匹配准确率
        
        精确匹配：预测文本与目标文本完全相同
        
        Returns:
            准确率（0-1之间）
        """
        if not self.results:
            return 0.0
        
        # 统计完全正确的预测数（跳过目标为None的情况）
        valid_results = [r for r in self.results if r['target'] is not None]
        
        if not valid_results:
            return 0.0
        
        correct = sum(1 for r in valid_results if r['prediction'] == r['target'])
        
        return correct / len(valid_results)
    
    def calculate_char_accuracy(self):
        """
        计算字符级准确率
        
        字符级准确率：预测正确的字符数占总字符数的比例
        
        Returns:
            字符级准确率（0-1之间）
        """
        if not self.results:
            return 0.0
        
        total_chars = 0
        correct_chars = 0
        
        for r in self.results:
            pred = r['prediction']
            target = r['target']
            
            # 跳过目标为None的情况
            if target is None:
                continue
            
            # 取较短序列的长度
            min_len = min(len(pred), len(target))
            total_chars += min_len
            
            # 逐字符比较
            for p, t in zip(pred[:min_len], target[:min_len]):
                if p == t:
                    correct_chars += 1
        
        return correct_chars / max(total_chars, 1)  # 防止除以0
    
    def print_results(self):
        """
        打印所有结果和统计信息
        
        输出格式：
        1. 逐个打印每个样本的源文本、目标文本和预测文本
        2. 打印总体统计信息（样本数、准确率、字符级准确率）
        """
        print("=" * 60)
        print("Translation Results")
        print("=" * 60)
        
        # 逐个打印结果
        for i, r in enumerate(self.results, 1):
            print(f"\nExample {i}:")
            print(f"Source: {r['source']}")
            print(f"Target: {r['target']}")
            print(f"Prediction: {r['prediction']}")
            if r['score'] is not None:
                print(f"Score: {r['score']:.4f}")
        
        # 打印统计信息
        print("\n" + "=" * 60)
        print(f"Total examples: {len(self.results)}")
        print(f"Accuracy: {self.calculate_accuracy() * 100:.2f}%")
        print(f"Character Accuracy: {self.calculate_char_accuracy() * 100:.2f}%")
        print("=" * 60)
    
    def save_results(self, filepath='results.json'):
        """
        将结果保存到JSON文件
        
        Args:
            filepath: 保存路径
        """
        # 构建输出字典
        output = {
            'results': self.results,
            'summary': {
                'total_examples': len(self.results),
                'accuracy': self.calculate_accuracy(),
                'char_accuracy': self.calculate_char_accuracy()
            }
        }
        
        # 写入文件（使用utf-8编码支持中文）
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def load_results(self, filepath='results.json'):
        """
        从JSON文件加载结果
        
        Args:
            filepath: 文件路径
        """
        if os.path.exists(filepath):
            # 读取文件
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 加载结果
            self.results = data['results']
            
            print(f"Results loaded from {filepath}")
        else:
            print(f"No results file found at {filepath}")