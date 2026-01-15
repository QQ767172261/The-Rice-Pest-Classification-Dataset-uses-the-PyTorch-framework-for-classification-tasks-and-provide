![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/135da95675c64ab48e90b99217b200c1.png)
水稻虫害分类数据集，包含14个类别共8417张图像：稻纵卷叶螟（rice leaf roller）、稻叶毛虫（rice leaf caterpillar）、稻潜叶蝇（paddy stem maggot）、水稻二化螟（asiatic rice borer）、水稻三化螟（yellow rice borer）、稻瘿蚊（rice gall midge）、稻秆蝇（Rice Stemfly）、褐稻虱（brown plant hopper）、白背飞虱（white backed plant）、灰飞虱（small brown plant）、稻水象甲（rice water weevil）、稻叶蝉（rice leafhopper）、谷物撒布机蓟马（grain spreader thrips）、稻苞虫（rice shell pest），训练集、验证集、测试集分别有5043、843、2531张

好的，针对水稻虫害分类数据集，我们将详细介绍如何准备数据、训练模型、评估模型和可视化结果。该数据集包含14个类别共8417张图像，分为训练集、验证集和测试集。我们将使用PyTorch框架进行分类任务，并提供完整的代码示例。

### 1. 环境准备

首先，确保你已经安装了必要的库和工具。你可以使用以下命令安装所需的库：

```bash
pip install torch torchvision
pip install numpy
pip install pandas
pip install matplotlib
pip install scikit-learn
pip install tqdm
pip install albumentations
```

### 2. 数据准备

假设你的数据集目录结构如下：

```
rice_pests/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels.csv
```

每个图像文件和对应的标签文件都以相同的文件名命名，例如 `0001.jpg` 和 `0001.xml`。

### 3. 创建数据加载器

创建一个数据加载器来读取图像和标签。我们使用PyTorch的`Dataset`和`DataLoader`类。

```python
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

class RicePestsDataset(Dataset):
    def __init__(self, data_dir, labels_csv, transform=None):
        self.data_dir = data_dir
        self.labels_df = pd.read_csv(labels_csv)
        self.transform = transform

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, index):
        img_path = os.path.join(self.data_dir, self.labels_df.iloc[index]['filename'])
        label = self.labels_df.iloc[index]['label']
        image = np.array(Image.open(img_path).convert("RGB"))

        if self.transform is not None:
            augmentations = self.transform(image=image)
            image = augmentations['image']

        return image, label

# 数据增强
transform = A.Compose(
    [
        A.Resize(height=224, width=224),
        A.Rotate(limit=35, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ]
)

# 创建数据加载器
train_dataset = RicePestsDataset(
    data_dir="rice_pests/images/train",
    labels_csv="rice_pests/labels_train.csv",
    transform=transform,
)

val_dataset = RicePestsDataset(
    data_dir="rice_pests/images/val",
    labels_csv="rice_pests/labels_val.csv",
    transform=transform,
)

test_dataset = RicePestsDataset(
    data_dir="rice_pests/images/test",
    labels_csv="rice_pests/labels_test.csv",
    transform=transform,
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
```

### 4. 定义模型

使用ResNet50作为基础模型进行分类任务。

```python
import torch
import torch.nn as nn
import torchvision.models as models

class RicePestsClassifier(nn.Module):
    def __init__(self, num_classes=14):
        super(RicePestsClassifier, self).__init__()
        self.model = models.resnet50(pretrained=True)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.model(x)

model = RicePestsClassifier(num_classes=14).to(device)
```

### 5. 训练模型

定义训练和验证函数。

```python
import torch.optim as optim
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_fn(loader, model, optimizer, loss_fn, scaler):
    loop = tqdm(loader)
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device)
        targets = targets.to(device)

        # Forward
        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Update tqdm loop
        loop.set_postfix(loss=loss.item())

def check_accuracy(loader, model, device="cuda"):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, targets in loader:
            data = data.to(device)
            targets = targets.to(device)

            scores = model(data)
            _, predictions = scores.max(1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)

    print(f"Accuracy: {correct / total * 100:.2f}%")
    model.train()

def main():
    model = RicePestsClassifier(num_classes=14).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(100):  # Number of epochs
        train_fn(train_loader, model, optimizer, loss_fn, scaler)
        check_accuracy(val_loader, model, device=device)

        # Save model
        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, f"rice_pests_classifier_checkpoint.pth.tar")

if __name__ == "__main__":
    main()
```

### 6. 评估模型

评估模型在测试集上的性能。

```python
def evaluate_model(test_loader, model, device="cuda"):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device)

            scores = model(data)
            _, predictions = scores.max(1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)

            all_preds.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    accuracy = correct / total * 100
    print(f"Test Accuracy: {accuracy:.2f}%")

    from sklearn.metrics import classification_report
    print(classification_report(all_targets, all_preds, target_names=class_names))

# 评估模型
evaluate_model(test_loader, model, device=device)
```

### 7. 可视化预测结果

使用以下Python代码来可视化模型的预测结果。

```python
import matplotlib.pyplot as plt

def visualize_predictions(loader, model, device="cuda", num_samples=5):
    model.eval()
    fig, ax = plt.subplots(num_samples, 2, figsize=(10, 5 * num_samples))

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device)
            y = y.to(device)
            preds = model(x)
            _, predictions = preds.max(1)

            for j in range(min(num_samples, x.shape[0])):
                ax[j, 0].imshow(x[j].cpu().permute(1, 2, 0))
                ax[j, 0].set_title(f"True: {class_names[y[j]]}")
                ax[j, 1].imshow(x[j].cpu().permute(1, 2, 0))
                ax[j, 1].set_title(f"Pred: {class_names[predictions[j]]}")

            if i >= num_samples - 1:
                break

    plt.show()

# 可视化预测结果
visualize_predictions(test_loader, model, device=device)
```


