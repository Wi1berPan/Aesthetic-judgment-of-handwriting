#python test_handwriting_model.py --model_path results/models/model_best.pth --data_dir datasets --output_dir test_results  --embedding_dim 128 --batch_size 32  --knn_k 5
"""
手写汉字嵌入模型测试脚本
用于评估训练好的模型性能和可视化嵌入空间
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from scipy.spatial.distance import pdist, squareform
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
# 导入项目模块
from networks import EmbeddingNet, EmbeddingNetL2, TripletNet
from datasets import HandwritingTripletDataset

# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

# 加载模型
def load_model(model_path, embedding_dim=128):
    """加载训练好的模型"""
    embedding_net = EmbeddingNetL2(embedding_dim=embedding_dim)
    model = TripletNet(embedding_net)
    
    # 加载模型权重
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f'成功加载模型: {model_path}')
    print(f'模型训练轮次: {checkpoint.get("epoch", "未知")}')
    print(f'模型验证损失: {checkpoint.get("loss", "未知"):.4f}')
    
    # 切换到评估模式
    model.eval()
    return model

# 提取嵌入
def extract_embeddings(model, dataloader, device):
    """从数据集中提取嵌入向量和标签"""
    embeddings = []
    labels = []
    characters = []
    images = []
    
    with torch.no_grad():
        for (anchor, positive, negative), label_batch in dataloader:
            # 只使用anchor图像提取嵌入
            anchor = anchor.to(device)
            anchor_embeddings = model.get_embedding(anchor)
            
            # 存储结果
            embeddings.extend(anchor_embeddings.cpu().numpy())
            labels.extend(label_batch.cpu().numpy())
            images.extend(anchor.cpu().numpy())
            
            # 获取字符名称
            for idx in label_batch.cpu().numpy():
                for char, char_idx in dataloader.dataset.char_to_idx.items():
                    if char_idx == idx:
                        characters.append(char)
                        break
    
    return np.array(embeddings), np.array(labels), characters, np.array(images)

# 可视化嵌入空间

def visualize_embeddings(embeddings, labels, characters, output_path, max_samples=500):
    """使用t-SNE可视化嵌入空间"""
    # -------------------------- 字体配置 --------------------------
    font_path = '/data/ypan/siamese-triplet/fonts/train/Std_FangZhengKaiTiJianTi.ttf'  # 你上传的字体文件路径
    font_prop = font_manager.FontProperties(fname=font_path)
    # -------------------------------------------------------------

    # 限制样本数量以提高性能
    if len(embeddings) > max_samples:
        indices = np.random.choice(len(embeddings), max_samples, replace=False)
        embeddings = embeddings[indices]
        labels = labels[indices]
        characters = [characters[i] for i in indices]
    
    # 使用t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # 创建可视化
    plt.figure(figsize=(14, 12))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                         c=labels, cmap='tab20', s=30, alpha=0.7)
    
    # 为部分点添加字符标签（中文支持）
    for i, char in enumerate(characters):
        if i % 8 == 0:  # 每隔几个点添加一个标签
            plt.annotate(char, 
                         (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                         fontsize=9, alpha=0.9,
                         fontproperties=font_prop,  # ✅ 必须加这一行！
                         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))
    
    plt.colorbar(scatter, label='Word class')
    plt.title('Embedding space visualization', fontsize=16, fontproperties=font_prop)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f'✅ 嵌入可视化已保存至: {output_path}')


# 计算嵌入统计指标
def calculate_embedding_stats(embeddings, labels):
    """计算嵌入空间的统计指标"""
    # 计算类内和类间距离
    unique_labels = np.unique(labels)
    intra_distances = []
    inter_distances = []
    
    for label in unique_labels:
        # 获取该类别的所有嵌入
        class_embeddings = embeddings[labels == label]
        if len(class_embeddings) > 1:
            # 计算类内距离
            dists = pdist(class_embeddings)
            intra_distances.extend(dists)
    
    # 计算类间距离（抽样计算以避免计算量过大）
    if len(unique_labels) > 1:
        sample_size = min(500, len(embeddings))
        indices = np.random.choice(len(embeddings), sample_size, replace=False)
        sampled_embeddings = embeddings[indices]
        sampled_labels = labels[indices]
        
        # 计算距离矩阵
        dist_matrix = squareform(pdist(sampled_embeddings))
        
        # 提取类间距离
        for i in range(len(sampled_labels)):
            for j in range(i+1, len(sampled_labels)):
                if sampled_labels[i] != sampled_labels[j]:
                    inter_distances.append(dist_matrix[i, j])
    
    # 计算统计指标
    stats = {
        'mean_intra_distance': np.mean(intra_distances) if intra_distances else 0,
        'std_intra_distance': np.std(intra_distances) if intra_distances else 0,
        'mean_inter_distance': np.mean(inter_distances) if inter_distances else 0,
        'std_inter_distance': np.std(inter_distances) if inter_distances else 0,
        'distance_ratio': np.mean(intra_distances) / max(np.mean(inter_distances), 1e-8) if intra_distances and inter_distances else 0
    }
    
    return stats

# KNN分类评估
def evaluate_knn(embeddings, labels, n_splits=5, n_neighbors=5):
    """使用KNN评估嵌入质量"""
    from sklearn.model_selection import KFold
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    accuracies = []
    
    for train_idx, test_idx in kf.split(embeddings):
        X_train, X_test = embeddings[train_idx], embeddings[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        
        # 训练KNN分类器
        knn = KNeighborsClassifier(n_neighbors=n_neighbors, metric='euclidean')
        knn.fit(X_train, y_train)
        
        # 预测并计算准确率
        y_pred = knn.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)
    
    return np.mean(accuracies), np.std(accuracies)

# 可视化距离分布
def visualize_distance_distributions(embeddings, labels, output_path):
    """可视化类内和类间距离分布"""
    unique_labels = np.unique(labels)
    intra_distances = []
    inter_distances = []
    
    # 计算类内距离
    for label in unique_labels:
        class_embeddings = embeddings[labels == label]
        if len(class_embeddings) > 1:
            dists = pdist(class_embeddings)
            intra_distances.extend(dists)
    
    # 计算类间距离（抽样）
    if len(unique_labels) > 1:
        # 为了效率，我们从每个类别中随机选择一个嵌入
        sample_embeddings = []
        sample_labels = []
        for label in unique_labels:
            class_embeddings = embeddings[labels == label]
            if len(class_embeddings) > 0:
                idx = np.random.choice(len(class_embeddings))
                sample_embeddings.append(class_embeddings[idx])
                sample_labels.append(label)
        
        sample_embeddings = np.array(sample_embeddings)
        dist_matrix = squareform(pdist(sample_embeddings))
        
        for i in range(len(sample_labels)):
            for j in range(i+1, len(sample_labels)):
                if sample_labels[i] != sample_labels[j]:
                    inter_distances.append(dist_matrix[i, j])
    
    # 绘制分布直方图
    plt.figure(figsize=(12, 6))
    
    if intra_distances:
        plt.hist(intra_distances, bins=50, alpha=0.6, label='class distance', color='blue')
    if inter_distances:
        plt.hist(inter_distances, bins=50, alpha=0.6, label='class distance', color='orange')
    
    plt.xlabel('Euclidean Distance')
    plt.ylabel('Frequency')
    plt.title('Distribution of Distances in Embedding Space')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f'距离分布可视化已保存至: {output_path}')

# 保存结果报告
def save_results_report(stats, knn_accuracy, output_path):
    """保存评估结果报告"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("手写汉字嵌入模型评估报告\n")
        f.write("="*50 + "\n\n")
        
        f.write("嵌入空间统计指标:\n")
        f.write(f"  平均类内距离: {stats['mean_intra_distance']:.4f} ± {stats['std_intra_distance']:.4f}\n")
        f.write(f"  平均类间距离: {stats['mean_inter_distance']:.4f} ± {stats['std_inter_distance']:.4f}\n")
        f.write(f"  距离比率 (类内/类间): {stats['distance_ratio']:.4f}\n\n")
        
        f.write("KNN分类评估:\n")
        f.write(f"  平均准确率: {knn_accuracy[0]:.4f} ± {knn_accuracy[1]:.4f}\n")
    
    print(f'评估报告已保存至: {output_path}')

# 主测试函数
def test_model(args):
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 检查CUDA
    cuda = torch.cuda.is_available()
    device = torch.device('cuda' if cuda else 'cpu')
    print(f'使用设备: {device}')
    
    # 加载模型
    model = load_model(args.model_path, args.embedding_dim)
    model = model.to(device)
    
    # 加载测试数据集
    test_dataset = HandwritingTripletDataset(
        root_dir=os.path.join(args.data_dir, 'test'),
        image_size=args.image_size
    )
    
    # 创建数据加载器
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=cuda
    )
    
    print(f'测试集大小: {len(test_dataset)} 字符')
    print(f'字符类别数量: {len(test_dataset.char_to_idx)}')
    
    # 提取嵌入
    print('开始提取嵌入...')
    embeddings, labels, characters, _ = extract_embeddings(model, test_loader, device)
    print(f'成功提取 {len(embeddings)} 个嵌入向量')
    
    # 计算嵌入统计指标
    print('计算嵌入统计指标...')
    stats = calculate_embedding_stats(embeddings, labels)
    
    # KNN评估
    print('执行KNN分类评估...')
    knn_accuracy = evaluate_knn(embeddings, labels, n_neighbors=args.knn_k)
    
    # 可视化嵌入空间
    print('可视化嵌入空间...')
    visualize_embeddings(
        embeddings, labels, characters, 
        os.path.join(args.output_dir, 'embeddings_visualization.png')
    )
    
    # 可视化距离分布
    print('可视化距离分布...')
    visualize_distance_distributions(
        embeddings, labels, 
        os.path.join(args.output_dir, 'distance_distribution.png')
    )
    
    # 保存评估报告
    save_results_report(
        stats, knn_accuracy, 
        os.path.join(args.output_dir, 'evaluation_report.txt')
    )
    
    print('测试完成！')

if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='手写汉字嵌入模型测试')
    
    # 模型和数据参数
    parser.add_argument('--model_path', type=str, required=True, help='模型文件路径')
    parser.add_argument('--data_dir', type=str, default='datasets', help='数据集根目录')
    parser.add_argument('--image_size', type=int, default=128, help='图像尺寸')
    parser.add_argument('--embedding_dim', type=int, default=128, help='嵌入维度')
    
    # 评估参数
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器的工作进程数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--knn_k', type=int, default=5, help='KNN的k值')
    
    # 输出参数
    parser.add_argument('--output_dir', type=str, default='test_results', help='输出目录')
    
    args = parser.parse_args()
    
    # 打印参数
    print('测试参数:')
    for key, value in vars(args).items():
        print(f'  {key}: {value}')
    
    # 开始测试
    test_model(args)