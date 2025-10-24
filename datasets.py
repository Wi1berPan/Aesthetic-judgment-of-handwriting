import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data.sampler import BatchSampler
from torchvision import transforms

class HandwritingTripletDataset(Dataset):
    def __init__(self, root_dir, image_size=128, augment=False):
        self.root_dir = root_dir
        # 获取所有字符目录
        self.char_dirs = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        # 获取字符名称作为标签
        self.characters = [os.path.basename(d) for d in self.char_dirs]
        # 创建字符到索引的映射
        self.char_to_idx = {char: idx for idx, char in enumerate(self.characters)}
        
        # 基础变换
        transform_list = [
            transforms.Grayscale(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ]
        
        # 如果需要数据增强
        if augment:
            transform_list.insert(1, transforms.RandomRotation(5))
            transform_list.insert(1, transforms.RandomAffine(0, translate=(0.05, 0.05)))
        
        self.transform = transforms.Compose(transform_list)
        
        # 验证每个字符目录是否包含必要的图片文件
        self._validate_data()

    def _validate_data(self):
        """验证数据集完整性"""
        valid_dirs = []
        valid_chars = []
        
        for char_dir, char in zip(self.char_dirs, self.characters):
            if (os.path.exists(os.path.join(char_dir, "std.png")) and
                os.path.exists(os.path.join(char_dir, "pos.png")) and
                os.path.exists(os.path.join(char_dir, "neg.png"))):
                valid_dirs.append(char_dir)
                valid_chars.append(char)
            else:
                print(f"警告: 字符目录 {char} 缺少必要的图片文件，已跳过")
        
        self.char_dirs = valid_dirs
        self.characters = valid_chars
        # 更新字符到索引的映射
        self.char_to_idx = {char: idx for idx, char in enumerate(self.characters)}

    def __len__(self):
        return len(self.char_dirs)

    def __getitem__(self, idx):
        char_dir = self.char_dirs[idx]
        character = self.characters[idx]
        
        # 加载图像
        try:
            anchor = Image.open(os.path.join(char_dir, "std.png"))
            positive = Image.open(os.path.join(char_dir, "pos.png"))
            negative = Image.open(os.path.join(char_dir, "neg.png"))
        except Exception as e:
            print(f"加载字符 {character} 的图像时出错: {e}")
            # 返回前一个字符的数据作为替代
            if idx > 0:
                return self.__getitem__(idx - 1)
            else:
                raise

        # 应用变换
        if self.transform:
            anchor = self.transform(anchor)
            positive = self.transform(positive)
            negative = self.transform(negative)
        
        # 返回三元组和字符标签
        # 返回索引作为标签，便于在在线三元组损失中使用
        label = torch.tensor(self.char_to_idx[character], dtype=torch.long)
        
        # 返回格式: ((anchor, positive, negative), label)
        return (anchor, positive, negative), label

# 添加导入torch
import torch


# class SiameseMNIST(Dataset):
#     """
#     Train: For each sample creates randomly a positive or a negative pair
#     Test: Creates fixed pairs for testing
#     """

#     def __init__(self, mnist_dataset):
#         self.mnist_dataset = mnist_dataset

#         self.train = self.mnist_dataset.train
#         self.transform = self.mnist_dataset.transform

#         if self.train:
#             self.train_labels = self.mnist_dataset.train_labels
#             self.train_data = self.mnist_dataset.train_data
#             self.labels_set = set(self.train_labels.numpy())
#             self.label_to_indices = {label: np.where(self.train_labels.numpy() == label)[0]
#                                      for label in self.labels_set}
#         else:
#             # generate fixed pairs for testing
#             self.test_labels = self.mnist_dataset.test_labels
#             self.test_data = self.mnist_dataset.test_data
#             self.labels_set = set(self.test_labels.numpy())
#             self.label_to_indices = {label: np.where(self.test_labels.numpy() == label)[0]
#                                      for label in self.labels_set}

#             random_state = np.random.RandomState(29)

#             positive_pairs = [[i,
#                                random_state.choice(self.label_to_indices[self.test_labels[i].item()]),
#                                1]
#                               for i in range(0, len(self.test_data), 2)]

#             negative_pairs = [[i,
#                                random_state.choice(self.label_to_indices[
#                                                        np.random.choice(
#                                                            list(self.labels_set - set([self.test_labels[i].item()]))
#                                                        )
#                                                    ]),
#                                0]
#                               for i in range(1, len(self.test_data), 2)]
#             self.test_pairs = positive_pairs + negative_pairs

#     def __getitem__(self, index):
#         if self.train:
#             target = np.random.randint(0, 2)
#             img1, label1 = self.train_data[index], self.train_labels[index].item()
#             if target == 1:
#                 siamese_index = index
#                 while siamese_index == index:
#                     siamese_index = np.random.choice(self.label_to_indices[label1])
#             else:
#                 siamese_label = np.random.choice(list(self.labels_set - set([label1])))
#                 siamese_index = np.random.choice(self.label_to_indices[siamese_label])
#             img2 = self.train_data[siamese_index]
#         else:
#             img1 = self.test_data[self.test_pairs[index][0]]
#             img2 = self.test_data[self.test_pairs[index][1]]
#             target = self.test_pairs[index][2]

#         img1 = Image.fromarray(img1.numpy(), mode='L')
#         img2 = Image.fromarray(img2.numpy(), mode='L')
#         if self.transform is not None:
#             img1 = self.transform(img1)
#             img2 = self.transform(img2)
#         return (img1, img2), target

#     def __len__(self):
#         return len(self.mnist_dataset)


# class TripletMNIST(Dataset):
#     """
#     Train: For each sample (anchor) randomly chooses a positive and negative samples
#     Test: Creates fixed triplets for testing
#     """

#     def __init__(self, mnist_dataset):
#         self.mnist_dataset = mnist_dataset
#         self.train = self.mnist_dataset.train
#         self.transform = self.mnist_dataset.transform

#         if self.train:
#             self.train_labels = self.mnist_dataset.train_labels
#             self.train_data = self.mnist_dataset.train_data
#             self.labels_set = set(self.train_labels.numpy())
#             self.label_to_indices = {label: np.where(self.train_labels.numpy() == label)[0]
#                                      for label in self.labels_set}

#         else:
#             self.test_labels = self.mnist_dataset.test_labels
#             self.test_data = self.mnist_dataset.test_data
#             # generate fixed triplets for testing
#             self.labels_set = set(self.test_labels.numpy())
#             self.label_to_indices = {label: np.where(self.test_labels.numpy() == label)[0]
#                                      for label in self.labels_set}

#             random_state = np.random.RandomState(29)

#             triplets = [[i,
#                          random_state.choice(self.label_to_indices[self.test_labels[i].item()]),
#                          random_state.choice(self.label_to_indices[
#                                                  np.random.choice(
#                                                      list(self.labels_set - set([self.test_labels[i].item()]))
#                                                  )
#                                              ])
#                          ]
#                         for i in range(len(self.test_data))]
#             self.test_triplets = triplets

#     def __getitem__(self, index):
#         if self.train:
#             img1, label1 = self.train_data[index], self.train_labels[index].item()
#             positive_index = index
#             while positive_index == index:
#                 positive_index = np.random.choice(self.label_to_indices[label1])
#             negative_label = np.random.choice(list(self.labels_set - set([label1])))
#             negative_index = np.random.choice(self.label_to_indices[negative_label])
#             img2 = self.train_data[positive_index]
#             img3 = self.train_data[negative_index]
#         else:
#             img1 = self.test_data[self.test_triplets[index][0]]
#             img2 = self.test_data[self.test_triplets[index][1]]
#             img3 = self.test_data[self.test_triplets[index][2]]

#         img1 = Image.fromarray(img1.numpy(), mode='L')
#         img2 = Image.fromarray(img2.numpy(), mode='L')
#         img3 = Image.fromarray(img3.numpy(), mode='L')
#         if self.transform is not None:
#             img1 = self.transform(img1)
#             img2 = self.transform(img2)
#             img3 = self.transform(img3)
#         return (img1, img2, img3), []

#     def __len__(self):
#         return len(self.mnist_dataset)


# class BalancedBatchSampler(BatchSampler):
#     """
#     BatchSampler - from a MNIST-like dataset, samples n_classes and within these classes samples n_samples.
#     Returns batches of size n_classes * n_samples
#     """

#     def __init__(self, labels, n_classes, n_samples):
#         self.labels = labels
#         self.labels_set = list(set(self.labels.numpy()))
#         self.label_to_indices = {label: np.where(self.labels.numpy() == label)[0]
#                                  for label in self.labels_set}
#         for l in self.labels_set:
#             np.random.shuffle(self.label_to_indices[l])
#         self.used_label_indices_count = {label: 0 for label in self.labels_set}
#         self.count = 0
#         self.n_classes = n_classes
#         self.n_samples = n_samples
#         self.n_dataset = len(self.labels)
#         self.batch_size = self.n_samples * self.n_classes

#     def __iter__(self):
#         self.count = 0
#         while self.count + self.batch_size < self.n_dataset:
#             classes = np.random.choice(self.labels_set, self.n_classes, replace=False)
#             indices = []
#             for class_ in classes:
#                 indices.extend(self.label_to_indices[class_][
#                                self.used_label_indices_count[class_]:self.used_label_indices_count[
#                                                                          class_] + self.n_samples])
#                 self.used_label_indices_count[class_] += self.n_samples
#                 if self.used_label_indices_count[class_] + self.n_samples > len(self.label_to_indices[class_]):
#                     np.random.shuffle(self.label_to_indices[class_])
#                     self.used_label_indices_count[class_] = 0
#             yield indices
#             self.count += self.n_classes * self.n_samples

#     def __len__(self):
#         return self.n_dataset // self.batch_size
