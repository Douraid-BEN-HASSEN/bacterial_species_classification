"""
🎯 CNN TRAINING SCRIPT FOR BACTERIAL SPECIES CLASSIFICATION
===========================================================

This script trains a CNN model to classify 33 bacterial species
from microscopic images of the DIBaS dataset.

USAGE COMMAND:
--------------
python scripts/train_cnn_script.py \
    --data_dir ./datasets/processed \
    --model_name bacterial_cnn \
    --architecture resnet50 \
    --batch_size 16 \
    --epochs 100 \
    --lr 0.0001

SUPPORTED ARCHITECTURES:
------------------------
- resnet34, resnet50, resnet101 : ImageNet transfer learning
- efficientnet_b0, efficientnet_b3 : Efficient for small datasets
- densenet121 : Dense connections

RECOMMENDATIONS:
----------------
✅ resnet50 or efficientnet_b0 to start
✅ Batch size 16 (small dataset)
✅ Learning rate 1e-4 with transfer learning
✅ Dropout 0.5 (strong regularization)
✅ 100+ epochs with early stopping
"""

import os
import sys
import argparse
import json
from datetime import datetime
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from classes.BacterialCNN import BacterialCNN, ModelManager
from classes.ImagePreprocessor import ImagePreprocessor


class BacterialDataset(Dataset):
    """Custom dataset for bacterial species images."""
    
    def __init__(self, root_dir, preprocessor, split='train'):
        """
        Args:
            root_dir: Dataset root directory
            preprocessor: ImagePreprocessor instance
            split: 'train', 'val' or 'test'
        """
        self.root_dir = os.path.join(root_dir, split)
        self.preprocessor = preprocessor
        self.split = split
        
        # Use torchvision ImageFolder to load data
        self.dataset = datasets.ImageFolder(self.root_dir)
        
        print(f"Dataset {split}: {len(self.dataset)} images")
        print(f"Classes ({len(self.dataset.classes)} species): {self.dataset.classes[:3]}... (display limited)")
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        
        # Preprocess image
        use_augmentation = (self.split == 'train')
        image = self.preprocessor.preprocess(image, use_augmentation=use_augmentation)
        
        return image, label


def main():
    parser = argparse.ArgumentParser(
        description="CNN training for bacterial species classification (33 classes)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage examples:
---------------
# ResNet50 training
python scripts/train_cnn_script.py --architecture resnet50 --batch_size 128 --lr 0.002 --epochs 100 --model_name resnet50_bacterial_128

# EfficientNet-B0 training (lighter, good for small datasets)
python scripts/train_cnn_script.py --architecture efficientnet_b0 --batch_size 32 --lr 0.0001 --epochs 100 --model_name efficientnet_b0_bacterial

"""
    )
    
    # Data
    parser.add_argument('--data_dir', type=str, default='datasets/processed',
                        help="Dataset directory (must contain train/val/test)")
    parser.add_argument('--model_name', type=str, default='bacterial_cnn',
                        help="Model name to save")
    
    # Architecture
    parser.add_argument('--architecture', type=str, default='resnet50',
                        choices=['resnet34', 'resnet50', 'resnet101', 'efficientnet_b0', 'efficientnet_b3', 'densenet121'],
                        help="CNN architecture (default: resnet50)")
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help="Use pre-trained ImageNet weights (RECOMMENDED)")
    parser.add_argument('--freeze_backbone', type=lambda x: x.lower() == 'true', default=True,
                        help="Freeze backbone during initial training (default: True)")
    parser.add_argument('--unfreeze_epoch', type=int, default=10,
                        help="Epoch to unfreeze backbone for fine-tuning (0=never, -1=from start, default: 10)")
    parser.add_argument('--dropout', type=float, default=0.6,
                        help="Dropout rate (default: 0.6 - strong regularization to avoid overfitting)")
    
    # Hyperparameters
    parser.add_argument('--epochs', type=int, default=100,
                        help="Number of epochs (default: 100)")
    parser.add_argument('--batch_size', type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument('--lr', type=float, default=0.001,
                        help="Learning rate (default: 0.001 for transfer learning)")
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help="Weight decay for regularization (default: 1e-4)")
    parser.add_argument('--image_size', type=int, default=224,
                        help="Image size (default: 224x224)")
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=20,
                        help="Patience for early stopping (default: 20)")
    
    # Other
    parser.add_argument('--num_workers', type=int, default=0,
                        help="Number of workers for DataLoader (default: 0 for Windows)")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🎯 CNN TRAINING - BACTERIAL SPECIES CLASSIFICATION")
    print("="*80)
    print(f"\n⚙️  CONFIGURATION:")
    for arg, value in vars(args).items():
        print(f"   {arg:20s} : {value}")
    print("="*80)
    
    # Seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Create preprocessor
    print("\n📊 Creating preprocessors...")
    train_preprocessor = ImagePreprocessor(image_size=args.image_size, 
                                          normalize=True, augment=True)
    val_preprocessor = ImagePreprocessor(image_size=args.image_size,
                                        normalize=True, augment=False)
    
    # Load datasets
    print("\n📁 Loading datasets...")
    train_dataset = BacterialDataset(args.data_dir, train_preprocessor, 'train')
    val_dataset = BacterialDataset(args.data_dir, val_preprocessor, 'val')
    test_dataset = BacterialDataset(args.data_dir, val_preprocessor, 'test')
    
    num_classes = len(train_dataset.dataset.classes)
    print(f"\n   Number of species detected: {num_classes}")
    
    if num_classes != 33:
        print(f"   ⚠️  Warning: {num_classes} classes detected (33 expected)")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=args.num_workers)
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    
    # Create model
    print(f"\n🧠 Creating model {args.architecture}...")
    model = BacterialCNN(
        architecture=args.architecture,
        num_classes=num_classes,
        pretrained=args.pretrained,
        dropout=args.dropout
    )
    
    # Freeze backbone if requested (recommended for initial phase)
    if args.freeze_backbone and args.unfreeze_epoch != -1:
        model.freeze_backbone()
        print("   ❄️  Backbone frozen - training classifier only")
        if args.unfreeze_epoch > 0:
            print(f"   📅 Unfreeze scheduled at epoch {args.unfreeze_epoch}")
    else:
        print("   🔥 Backbone unfrozen - complete fine-tuning from the start")
    
    print(f"   Total parameters: {model.count_parameters():,}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Create save directory
    model_dir = os.path.join('models', args.model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # Train with ModelManager
    print(f"\n🚀 Starting training with ModelManager...")
    
    # Determine unfreeze_epoch
    unfreeze = args.unfreeze_epoch if args.freeze_backbone else -1
    
    history = ModelManager.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        n_epochs=args.epochs,
        device=device,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        save_dir=model_dir,
        model_name=args.model_name,
        unfreeze_epoch=unfreeze
    )
    
    # Save history to JSON
    history_path = os.path.join(model_dir, f'{args.model_name}_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n📄 History saved: {history_path}")
    
    # Save metadata
    metadata = {
        'architecture': args.architecture,
        'pretrained': args.pretrained,
        'freeze_backbone': args.freeze_backbone,
        'unfreeze_epoch': args.unfreeze_epoch,
        'dropout': args.dropout,
        'image_size': args.image_size,
        'num_classes': num_classes,
        'class_names': train_dataset.dataset.classes,
        'best_val_acc': max(history['val_acc']),
        'epochs_trained': len(history['train_loss']),
        'total_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'patience': args.patience,
        'seed': args.seed,
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'improvements': 'v2: simplified classifier, moderate augmentation, progressive unfreezing'
    }
    metadata_path = os.path.join(model_dir, f'{args.model_name}_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"📄 Metadata saved: {metadata_path}")
    
    # Create plots with ModelManager
    plot_path = os.path.join(model_dir, f'{args.model_name}_training.png')
    ModelManager.plot_history(history, plot_path)

if __name__ == "__main__":
    main()
