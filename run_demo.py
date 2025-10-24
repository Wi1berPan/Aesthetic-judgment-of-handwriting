#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写汉字嵌入模型演示脚本
提供简单的命令行接口来运行训练和测试流程
"""

import os
import subprocess
import argparse

def run_training(args):
    """运行模型训练"""
    # 构建训练命令
    cmd = [
        'python', 'train_handwriting_model.py',
        '--data_dir', args.data_dir,
        '--output_dir', args.output_dir,
        '--image_size', str(args.image_size),
        '--embedding_dim', str(args.embedding_dim),
        '--loss_type', args.loss_type,
        '--margin', str(args.margin),
        '--batch_size', str(args.batch_size),
        '--epochs', str(args.epochs),
        '--lr', str(args.lr),
        '--num_workers', str(args.num_workers)
    ]
    
    # 添加可选参数
    if args.augment:
        cmd.append('--augment')
    
    if args.pretrained_model:
        cmd.extend(['--pretrained_model', args.pretrained_model])
    
    print(f'开始训练模型...')
    print(f'命令: {' '.join(cmd)}')
    
    # 执行训练命令
    subprocess.run(cmd, check=True)

def run_testing(args):
    """运行模型测试"""
    # 设置默认的最佳模型路径
    if not args.model_path and args.output_dir:
        args.model_path = os.path.join(args.output_dir, 'models', 'model_best.pth')
        print(f'使用默认的最佳模型: {args.model_path}')
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        print(f'错误: 模型文件不存在 - {args.model_path}')
        return
    
    # 构建测试命令
    cmd = [
        'python', 'test_handwriting_model.py',
        '--model_path', args.model_path,
        '--data_dir', args.data_dir,
        '--output_dir', args.test_output_dir,
        '--image_size', str(args.image_size),
        '--embedding_dim', str(args.embedding_dim),
        '--batch_size', str(args.batch_size),
        '--num_workers', str(args.num_workers)
    ]
    
    print(f'开始测试模型...')
    print(f'命令: {' '.join(cmd)}')
    
    # 执行测试命令
    subprocess.run(cmd, check=True)

def run_full_pipeline(args):
    """运行完整的训练和测试流程"""
    # 先运行训练
    run_training(args)
    
    # 然后运行测试
    # 自动使用训练产生的最佳模型
    args.model_path = os.path.join(args.output_dir, 'models', 'model_best.pth')
    run_testing(args)

def main():
    parser = argparse.ArgumentParser(description='手写汉字嵌入模型演示')
    subparsers = parser.add_subparsers(dest='mode', help='运行模式: train, test 或 full')
    
    # 训练子命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--data_dir', type=str, default='datasets', help='数据集根目录')
    train_parser.add_argument('--output_dir', type=str, default='results', help='训练结果输出目录')
    train_parser.add_argument('--image_size', type=int, default=128, help='图像尺寸')
    train_parser.add_argument('--embedding_dim', type=int, default=128, help='嵌入维度')
    train_parser.add_argument('--loss_type', type=str, default='triplet', choices=['triplet', 'online_triplet'], help='损失函数类型')
    train_parser.add_argument('--margin', type=float, default=0.5, help='三元组损失的margin参数')
    train_parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    train_parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    train_parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    train_parser.add_argument('--num_workers', type=int, default=4, help='数据加载器的工作进程数')
    train_parser.add_argument('--augment', action='store_true', help='是否使用数据增强')
    train_parser.add_argument('--pretrained_model', type=str, default=None, help='预训练模型路径')
    
    # 测试子命令
    test_parser = subparsers.add_parser('test', help='测试模型')
    test_parser.add_argument('--model_path', type=str, default=None, help='模型文件路径')
    test_parser.add_argument('--data_dir', type=str, default='datasets', help='数据集根目录')
    test_parser.add_argument('--output_dir', type=str, default='results', help='训练结果目录（用于查找最佳模型）')
    test_parser.add_argument('--test_output_dir', type=str, default='test_results', help='测试结果输出目录')
    test_parser.add_argument('--image_size', type=int, default=128, help='图像尺寸')
    test_parser.add_argument('--embedding_dim', type=int, default=128, help='嵌入维度')
    test_parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    test_parser.add_argument('--num_workers', type=int, default=4, help='数据加载器的工作进程数')
    
    # 完整流程子命令
    full_parser = subparsers.add_parser('full', help='运行完整的训练和测试流程')
    full_parser.add_argument('--data_dir', type=str, default='datasets', help='数据集根目录')
    full_parser.add_argument('--output_dir', type=str, default='results', help='训练结果输出目录')
    full_parser.add_argument('--test_output_dir', type=str, default='test_results', help='测试结果输出目录')
    full_parser.add_argument('--image_size', type=int, default=128, help='图像尺寸')
    full_parser.add_argument('--embedding_dim', type=int, default=128, help='嵌入维度')
    full_parser.add_argument('--loss_type', type=str, default='triplet', choices=['triplet', 'online_triplet'], help='损失函数类型')
    full_parser.add_argument('--margin', type=float, default=0.5, help='三元组损失的margin参数')
    full_parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    full_parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    full_parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    full_parser.add_argument('--num_workers', type=int, default=4, help='数据加载器的工作进程数')
    full_parser.add_argument('--augment', action='store_true', help='是否使用数据增强')
    full_parser.add_argument('--pretrained_model', type=str, default=None, help='预训练模型路径')
    
    args = parser.parse_args()
    
    # 根据模式运行相应的功能
    if args.mode == 'train':
        run_training(args)
    elif args.mode == 'test':
        run_testing(args)
    elif args.mode == 'full':
        run_full_pipeline(args)
    else:
        parser.print_help()
        print('\n使用示例:')
        print('  # 仅训练模型')
        print('  python run_demo.py train --data_dir datasets --output_dir results --augment')
        print('\n  # 仅测试模型')
        print('  python run_demo.py test --model_path results/models/model_best.pth')
        print('\n  # 运行完整的训练和测试流程')
        print('  python run_demo.py full --data_dir datasets --output_dir results --augment')

if __name__ == '__main__':
    main()