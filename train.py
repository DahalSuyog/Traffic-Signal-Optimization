# train.py
import torch
from torch.utils.data import DataLoader
from model import fasterRCNN_resnet18
from dataset import CustomDataset, get_transform

def collate_fn(batch):
    return tuple(zip(*batch))


def train_model(dataset_path, num_epochs=10, device='cpu', batch_size=2, lr=0.005):
    device = torch.device(device)
    # 1) Prepare dataset and loader
    dataset = CustomDataset(dataset_path, transforms=get_transform(train=True))
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )

    # 2) Build model
    model = fasterRCNN_resnet18(num_classes=3)  # 0=background,1=car,2=motorbike
    model.to(device)

    # 3) Optimizer & scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    # 4) Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, targets in data_loader:
            # images: tuple of Tensors; targets: tuple of dicts
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            running_loss += losses.item()

        scheduler.step()
        print(f"[Epoch {epoch+1}/{num_epochs}] Loss: {running_loss:.4f}")

    # 5) Save the trained model
    torch.save({'model_state_dict': model.state_dict()},
               'model/best_model1.pth')
    
