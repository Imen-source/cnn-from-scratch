from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(data_dir, batch_size, augmentation):

    transform_basic = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    transform_augmented = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(28, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_transform = transform_augmented if augmentation else transform_basic

    train_dataset = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=train_transform
    )

    test_dataset = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=transform_basic
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
