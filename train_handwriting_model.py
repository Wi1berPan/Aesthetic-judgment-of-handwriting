#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写汉字嵌入模型训练脚本（已修正）
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm  # 用于进度条

# 导入项目模块
from networks import EmbeddingNet, EmbeddingNetL2, TripletNet
from losses import TripletLoss, OnlineTripletLoss
from datasets import HandwritingTripletDataset
from utils import RandomNegativeTripletSelector, SemihardNegativeTripletSelector

# 设置随机种子以保证可重复性
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 保存训练日志
def save_log(logs, log_path):
    with open(log_path, 'a', encoding='utf-8') as f:  # 使用追加模式
        for log in logs:
            f.write(log + '\n')

# 计算嵌入空间的统计指标（保持你原有实现）
def calculate_metrics(anchor_embeddings, positive_embeddings, negative_embeddings):
    ap_distances = torch.norm(anchor_embeddings - positive_embeddings, dim=1)
    an_distances = torch.norm(anchor_embeddings - negative_embeddings, dim=1)
    avg_ap_distance = ap_distances.mean().item()
    avg_an_distance = an_distances.mean().item()
    accuracy = (ap_distances < an_distances).float().mean().item()
    effective_triplets = (ap_distances >= an_distances).float().mean().item()
    return {
        'avg_ap_distance': avg_ap_distance,
        'avg_an_distance': avg_an_distance,
        'accuracy': accuracy,
        'effective_triplets': effective_triplets,
        'distance_ratio': avg_ap_distance / max(avg_an_distance, 1e-8)
    }

# 可视化嵌入（调整 perplexity，检查样本数）
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.manifold import TSNE

def visualize_embeddings(embeddings, labels, characters, epoch, output_dir):
    """
    使用 t-SNE 可视化全部样本的嵌入空间（支持中文）
    """
    if len(embeddings) < 2:
        print(f"⚠️ 样本太少（{len(embeddings)}），跳过 t-SNE 可视化")
        return

    # ------------------------- 字体设置 -------------------------
    font_path = '/data/ypan/siamese-triplet/fonts/train/Std_FangZhengKaiTiJianTi.ttf'
    if not os.path.exists(font_path):
        print(f"⚠️ 找不到字体文件: {font_path}，将使用默认字体（可能导致中文乱码）")
        font_prop = None
    else:
        font_prop = font_manager.FontProperties(fname=font_path)
    # -----------------------------------------------------------

    n_samples = len(embeddings)

    # 自动设置 perplexity（必须 < n_samples）
    perplexity = min(30, max(2, n_samples // 3))
    if perplexity >= n_samples:
        perplexity = max(1, n_samples - 1)

    print(f"🧠 正在执行 t-SNE 可视化，共 {n_samples} 个样本，perplexity={perplexity} ...")

    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    embeddings_tsne = tsne.fit_transform(embeddings)

    # ------------------------- 绘图部分 -------------------------
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(
        embeddings_tsne[:, 0],
        embeddings_tsne[:, 1],
        c=labels, cmap='tab20', s=25, alpha=0.7
    )

    # 为部分点添加汉字标签（可适当稀释防止重叠）
    for i, char in enumerate(characters):

        plt.annotate(
            char,
            (embeddings_tsne[i, 0], embeddings_tsne[i, 1]),
            fontsize=7,
            alpha=0.8,
            fontproperties=font_prop
        )

    plt.colorbar(scatter, label='Word class')
    plt.title(f'Embedding space visualization (Epoch {epoch})', fontproperties=font_prop)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f'embeddings_epoch_{epoch}.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f'✅ 嵌入空间可视化已保存至: {save_path}')

# 绘制训练曲线（保持）
def plot_training_curves(train_losses, val_losses, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='train loss')
    plt.plot(val_losses, label='val loss')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title('train and val loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300)
    plt.close()

# 主训练函数（主要修正点在验证循环以及安全检查）
def train_model(args):
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'visualizations'), exist_ok=True)

    cuda = torch.cuda.is_available()
    device = torch.device('cuda' if cuda else 'cpu')
    print(f'device: {device}')

    # 加载数据集
    train_dataset = HandwritingTripletDataset(
        root_dir=os.path.join(args.data_dir, 'train'),
        image_size=args.image_size,
        augment=args.augment
    )

    test_dataset = HandwritingTripletDataset(
        root_dir=os.path.join(args.data_dir, 'test'),
        image_size=args.image_size
    )

    print(f'训练集大小: {len(train_dataset)} 字符')
    print(f'测试集大小: {len(test_dataset)} 字符')
    print(f'字符类别数量: {len(set(train_dataset.characters))}')

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=cuda,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=cuda
    )

    embedding_net = EmbeddingNetL2(embedding_dim=args.embedding_dim)
    model = TripletNet(embedding_net)

    if args.pretrained_model:
        try:
            checkpoint = torch.load(args.pretrained_model)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f'成功加载预训练模型: {args.pretrained_model}')
        except Exception as e:
            print(f'加载预训练模型失败: {e}')

    if cuda:
        model = model.cuda()

    if args.loss_type == 'triplet':
        loss_fn = TripletLoss(margin=args.margin)
    elif args.loss_type == 'online_triplet':
        if args.triplet_selector == 'semihard':
            triplet_selector = SemihardNegativeTripletSelector(args.margin)
        else:
            triplet_selector = RandomNegativeTripletSelector(args.margin)
        loss_fn = OnlineTripletLoss(args.margin, triplet_selector)
    else:
        raise ValueError(f'不支持的损失类型: {args.loss_type}')

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=args.scheduler_gamma,
                                               patience=args.scheduler_patience, verbose=True)

    print(f'开始训练 {args.epochs} 轮...')

    logs = []
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        # 训练一个 epoch（使用样本累加更稳健）
        model.train()
        train_loss = 0.0
        total_train_samples = 0

        with tqdm(total=len(train_loader), desc=f'Epoch {epoch+1}/{args.epochs}', unit='batch') as pbar:
            for batch_idx, ((anchor, positive, negative), labels) in enumerate(train_loader):
                if cuda:
                    anchor, positive, negative = anchor.cuda(), positive.cuda(), negative.cuda()
                    labels = labels.cuda()

                optimizer.zero_grad()
                anchor_output, positive_output, negative_output = model(anchor, positive, negative)

                if args.loss_type == 'triplet':
                    loss = loss_fn(anchor_output, positive_output, negative_output)
                    if isinstance(loss, (tuple, list)):
                        loss = loss[0]
                else:
                    embeddings = torch.cat([anchor_output, positive_output, negative_output], dim=0)
                    batch_size = anchor.size(0)
                    extended_labels = torch.cat([labels, labels, labels + batch_size], dim=0)
                    out = loss_fn(embeddings, extended_labels)
                    if isinstance(out, (tuple, list)):
                        loss = out[0]
                    else:
                        loss = out

                # 防护：确保 loss 是 tensor
                if not isinstance(loss, torch.Tensor):
                    loss = torch.tensor(float(loss), device=device)

                loss.backward()
                optimizer.step()

                batch_n = anchor.size(0)
                train_loss += float(loss.item()) * batch_n
                total_train_samples += batch_n

                pbar.set_postfix(loss=f'{loss.item():.6f}')
                pbar.update(1)

        avg_train_loss = train_loss / total_train_samples if total_train_samples > 0 else float('nan')
        train_losses.append(avg_train_loss)

        # 验证模型（健壮实现）
        model.eval()
        val_loss = 0.0
        total_val_samples = 0
        all_anchor_embeddings = []
        all_labels = []
        all_characters = []

        if len(test_dataset) == 0:
            print("⚠️ 测试集为空，跳过验证与可视化")
            avg_val_loss = float('nan')
            val_losses.append(avg_val_loss)
            # 更新 lr scheduler with nan 安全处理（使用 last training loss）
            try:
                scheduler.step(avg_train_loss)
            except Exception:
                pass
        else:
            with torch.no_grad():
                for batch_idx, ((anchor, positive, negative), labels) in enumerate(test_loader):
                    extra_info = None  # 默认值，避免未定义
                    if cuda:
                        anchor, positive, negative = anchor.cuda(), positive.cuda(), negative.cuda()
                        labels = labels.cuda()

                    anchor_output, positive_output, negative_output = model(anchor, positive, negative)

                    if args.loss_type == 'triplet':
                        loss = loss_fn(anchor_output, positive_output, negative_output)
                        if isinstance(loss, (tuple, list)):
                            loss = loss[0]
                    else:
                        embeddings = torch.cat([anchor_output, positive_output, negative_output], dim=0)
                        batch_size = anchor.size(0)
                        extended_labels = torch.cat([labels, labels, labels + batch_size], dim=0)
                        out = loss_fn(embeddings, extended_labels)
                        if isinstance(out, (tuple, list)):
                            loss = out[0]
                            extra_info = out[1] if len(out) > 1 else None
                        else:
                            loss = out

                    # 将损失转为 float
                    if isinstance(loss, torch.Tensor):
                        batch_loss_value = float(loss.item())
                    else:
                        batch_loss_value = float(loss)

                    batch_n = anchor.size(0)
                    total_val_samples += batch_n
                    val_loss += batch_loss_value * batch_n

                    if batch_idx < 5:
                        print(f'[VAL] epoch {epoch+1} batch {batch_idx} batch_size {batch_n} batch_loss {batch_loss_value:.8f} extra_info {extra_info}')

                    all_anchor_embeddings.extend(anchor_output.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    for idx in labels.cpu().numpy():
                        for char, char_idx in test_dataset.char_to_idx.items():
                            if char_idx == idx:
                                all_characters.append(char)
                                break

            avg_val_loss = val_loss / total_val_samples if total_val_samples > 0 else float('nan')
            val_losses.append(avg_val_loss)
            # 更新学习率调度器
            try:
                scheduler.step(avg_val_loss)
            except Exception:
                # 某些 scheduler 在传入 nan 会报错，降级为使用 train loss
                scheduler.step(avg_train_loss)

        # 保存最佳模型
        if not np.isnan(avg_val_loss) and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_path = os.path.join(args.output_dir, 'models', 'model_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
            }, best_model_path)
            print(f'最佳模型已保存至 {best_model_path}')

        log_msg = f'Epoch [{epoch+1}/{args.epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss if not np.isnan(avg_val_loss) else "nan"}, Best Val Loss: {best_val_loss if best_val_loss < float("inf") else "inf"}'
        print(log_msg)
        logs.append(log_msg)

        # 保存模型
        if (epoch + 1) % args.save_interval == 0:
            model_path = os.path.join(args.output_dir, 'models', f'model_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
            }, model_path)
            print(f'模型已保存至 {model_path}')

        # 可视化嵌入（每隔一定轮次）
                # ============================ 可视化嵌入 ============================
        if (epoch + 1) % args.visualize_interval == 0:
            model.eval()

            # ---------- (1) 验证集可视化 ----------
            if len(all_anchor_embeddings) > 0:
                visualize_embeddings(
                    np.array(all_anchor_embeddings),
                    np.array(all_labels),
                    all_characters,
                    epoch + 1,
                    os.path.join(args.output_dir, 'visualizations_val')
                )
                print(f'✅ 验证集嵌入可视化已保存至 visualizations_val/embeddings_epoch_{epoch+1}.png')

            # ---------- (2) 训练集可视化 ----------
            print(f'🧩 正在生成训练集嵌入可视化 (Epoch {epoch+1}) ...')
            all_train_embeddings = []
            all_train_labels = []
            all_train_chars = []

            with torch.no_grad():
                for (anchor, _, _), labels in tqdm(train_loader, desc='Embedding Train Set', leave=False):
                    if cuda:
                        anchor = anchor.cuda()
                    anchor_output = model.embedding_net(anchor)
                    all_train_embeddings.extend(anchor_output.cpu().numpy())
                    all_train_labels.extend(labels.cpu().numpy())
                    for idx in labels.cpu().numpy():
                        for char, char_idx in train_dataset.char_to_idx.items():
                            if char_idx == idx:
                                all_train_chars.append(char)
                                break

            visualize_embeddings(
                np.array(all_train_embeddings),
                np.array(all_train_labels),
                all_train_chars,
                epoch + 1,
                os.path.join(args.output_dir, 'visualizations_train')
            )
            print(f'✅ 训练集嵌入可视化已保存至 visualizations_train/embeddings_epoch_{epoch+1}.png')

        # 保存训练日志
        save_log([log_msg], os.path.join(args.output_dir, 'training_log.txt'))

    # 保存最终模型
    final_model_path = os.path.join(args.output_dir, 'models', 'model_final.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': val_losses[-1] if len(val_losses) > 0 else float('nan'),
    }, final_model_path)
    print(f'最终模型已保存至 {final_model_path}')

    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, os.path.join(args.output_dir, 'visualizations'))
    print(f'训练曲线已保存至 {args.output_dir}/visualizations/training_curves.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='手写汉字嵌入模型训练')

    parser.add_argument('--data_dir', type=str, default='datasets', help='数据集根目录')
    parser.add_argument('--image_size', type=int, default=128, help='图像尺寸')
    parser.add_argument('--augment', action='store_true', help='是否使用数据增强')

    parser.add_argument('--embedding_dim', type=int, default=128, help='嵌入维度')
    parser.add_argument('--loss_type', type=str, default='triplet', choices=['triplet', 'online_triplet'],
                        help='损失函数类型')
    parser.add_argument('--margin', type=float, default=0.5, help='三元组损失的margin参数')
    parser.add_argument('--triplet_selector', type=str, default='semihard', choices=['random', 'semihard'],
                        help='三元组选择策略（仅在线损失时有效）')
    parser.add_argument('--pretrained_model', type=str, default=None, help='预训练模型路径')

    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='权重衰减')
    parser.add_argument('--scheduler_gamma', type=float, default=0.1, help='学习率调度器衰减率')
    parser.add_argument('--scheduler_patience', type=int, default=5, help='学习率调度器耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器的工作进程数')

    parser.add_argument('--output_dir', type=str, default='results', help='输出目录')
    parser.add_argument('--log_interval', type=int, default=10, help='日志打印间隔')
    parser.add_argument('--save_interval', type=int, default=10, help='模型保存间隔')
    parser.add_argument('--visualize_interval', type=int, default=10, help='嵌入可视化间隔')

    args = parser.parse_args()

    print('训练参数:')
    for key, value in vars(args).items():
        print(f'  {key}: {value}')

    train_model(args)
