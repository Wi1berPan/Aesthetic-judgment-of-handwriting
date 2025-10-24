import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super(EmbeddingNet, self).__init__()
        self.convnet = nn.Sequential(
            nn.Conv2d(1, 32, 5), nn.PReLU(),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(32, 64, 5), nn.PReLU(),
            nn.MaxPool2d(2, stride=2),
            nn.AdaptiveAvgPool2d((4, 4))  # 输出固定 64x4x4
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.PReLU(),
            nn.Linear(256, 256),
            nn.PReLU(),
            nn.Linear(256, embedding_dim)
        )

    def forward(self, x):
        x = self.convnet(x)
        x = self.fc(x)
        return x

    def get_embedding(self, x):
        return self.forward(x)


class EmbeddingNetL2(EmbeddingNet):
    """L2 正则化输出的 Embedding"""
    def __init__(self, embedding_dim=128):
        super().__init__(embedding_dim)

    def forward(self, x):
        output = super().forward(x)
        output = F.normalize(output, p=2, dim=1)
        return output

    def get_embedding(self, x):
        return self.forward(x)


class ClassificationNet(nn.Module):
    """基于 embedding 的分类网络"""
    def __init__(self, embedding_net, n_classes):
        super().__init__()
        self.embedding_net = embedding_net
        self.nonlinear = nn.PReLU()
        self.fc1 = nn.Linear(embedding_net.fc[-1].out_features, n_classes)

    def forward(self, x):
        output = self.embedding_net(x)
        output = self.nonlinear(output)
        scores = F.log_softmax(self.fc1(output), dim=-1)
        return scores

    def get_embedding(self, x):
        return self.nonlinear(self.embedding_net(x))


class SiameseNet(nn.Module):
    """Siamese 网络"""
    def __init__(self, embedding_net):
        super().__init__()
        self.embedding_net = embedding_net

    def forward(self, x1, x2):
        output1 = self.embedding_net(x1)
        output2 = self.embedding_net(x2)
        return output1, output2

    def get_embedding(self, x):
        return self.embedding_net(x)


class TripletNet(nn.Module):
    """Triplet 网络"""
    def __init__(self, embedding_net):
        super().__init__()
        self.embedding_net = embedding_net

    def forward(self, x1, x2, x3):
        output1 = self.embedding_net(x1)
        output2 = self.embedding_net(x2)
        output3 = self.embedding_net(x3)
        return output1, output2, output3

    def get_embedding(self, x):
        return self.embedding_net(x)


if __name__ == "__main__":
    # 测试网络输出尺寸
    model = TripletNet(EmbeddingNetL2())
    a = torch.randn(2, 1, 128, 128)
    p = torch.randn(2, 1, 128, 128)
    n = torch.randn(2, 1, 128, 128)
    a_emb, p_emb, n_emb = model(a, p, n)
    print("Anchor embedding shape:", a_emb.shape)
    print("Positive embedding shape:", p_emb.shape)
    print("Negative embedding shape:", n_emb.shape)
