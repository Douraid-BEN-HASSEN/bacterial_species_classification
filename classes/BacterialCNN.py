"""
CNN Model for Bacterial Species Classification.
Architecture based on pre-trained models (ResNet, EfficientNet, DenseNet).
Adapted for multi-class classification (33 species).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class BacterialCNN(nn.Module):
    """
    CNN to classify microscopic images of bacteria into 33 species.
    
    Uses transfer learning with architectures pre-trained on ImageNet,
    then adapts the final layer for 33 classes.
    """
    
    def __init__(self, num_classes=33, pretrained=True, architecture='resnet50', dropout=0.5):
        """
        Args:
            num_classes (int): Number of bacterial species (default: 33 for DIBaS)
            pretrained (bool): Use ImageNet pre-trained weights
            architecture (str): Base architecture ('resnet34', 'resnet50', 'resnet101',
                               'efficientnet_b0', 'efficientnet_b3', 'densenet121')
            dropout (float): Dropout rate for regularization (0.3-0.7)
        """
        super(BacterialCNN, self).__init__()
        
        self.num_classes = num_classes
        self.architecture = architecture
        self.dropout = dropout
        
        # Select architecture with pre-trained weights
        if architecture == 'resnet34':
            if pretrained:
                self.backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.resnet34(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove final layer
            
        elif architecture == 'resnet50':
            if pretrained:
                self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            else:
                self.backbone = models.resnet50(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            
        elif architecture == 'resnet101':
            if pretrained:
                self.backbone = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
            else:
                self.backbone = models.resnet101(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            
        elif architecture == 'efficientnet_b0':
            if pretrained:
                self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.efficientnet_b0(weights=None)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif architecture == 'efficientnet_b3':
            if pretrained:
                self.backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.efficientnet_b3(weights=None)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif architecture == 'densenet121':
            if pretrained:
                self.backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.densenet121(weights=None)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Architecture {architecture} not supported. "
                           f"Choose from: resnet34, resnet50, resnet101, "
                           f"efficientnet_b0, efficientnet_b3, densenet121")
        
        # SIMPLIFIED classification layer to avoid overfitting
        # With small dataset, a simple classifier generalizes better
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            
        Returns:
            torch.Tensor: Classification logits [B, num_classes]
        """
        # Feature extraction with pre-trained backbone
        features = self.backbone(x)
        
        # Classification to 33 species
        out = self.classifier(features)
        
        return out
    
    def predict_proba(self, x):
        """
        Returns class probabilities (with softmax).
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            
        Returns:
            torch.Tensor: Probabilities [B, num_classes]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict_top_k(self, x, k=3):
        """
        Returns the k most probable classes (useful for 33 classes).
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            k (int): Number of classes to return
            
        Returns:
            tuple: (top_k_probs, top_k_indices) - tensors [B, k]
        """
        probas = self.predict_proba(x)
        top_k_probs, top_k_indices = torch.topk(probas, k, dim=1)
        return top_k_probs, top_k_indices
    
    def get_features(self, x):
        """
        Extracts intermediate features (for visualization/analysis).
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            
        Returns:
            torch.Tensor: Extracted features [B, num_features]
        """
        with torch.no_grad():
            features = self.backbone(x)
        return features
    
    def freeze_backbone(self):
        """Freezes the backbone (for 2-stage fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")
    
    def unfreeze_backbone(self):
        """Unfreezes the backbone (for full fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen")
    
    def unfreeze_last_n_layers(self, n=10):
        """
        Unfreezes the last n layers of the backbone (progressive fine-tuning).
        
        Args:
            n (int): Number of layers to unfreeze
        """
        # Freeze everything first
        self.freeze_backbone()
        
        # Then unfreeze the last n layers
        layers = list(self.backbone.parameters())
        for param in layers[-n:]:
            param.requires_grad = True
        
        print(f"Last {n} layers of backbone unfrozen")
    
    def count_parameters(self):
        """
        Counts the total number of model parameters.
        
        Returns:
            int: Total number of parameters
        """
        return sum(p.numel() for p in self.parameters())
    
    def count_trainable_parameters(self):
        """
        Counts the number of trainable parameters.
        
        Returns:
            int: Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LightweightBacterialCNN(nn.Module):
    """
    Lightweight CNN for fast classification (if resources are limited).
    Without transfer learning, custom architecture for microscopy.
    """
    
    def __init__(self, num_classes=33, input_channels=3):
        """
        Args:
            num_classes (int): Number of bacterial species
            input_channels (int): Input channels (3 for RGB, 1 for grayscale)
        """
        super(LightweightBacterialCNN, self).__init__()
        
        self.num_classes = num_classes
        
        # Progressive convolutional blocks
        self.features = nn.Sequential(
            # Block 1: 224x224 -> 112x112
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 2: 112x112 -> 56x56
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 3: 56x56 -> 28x28
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 4: 28x28 -> 14x14
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 5: 14x14 -> 7x7
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class ModelManager:
    """
    Manager for training, saving, and loading CNN models.
    Similar to EmotionCNN but adapted for multi-class classification (33 species).
    """
    
    @staticmethod
    def train_model(
        model: nn.Module,
        train_loader,
        val_loader,
        test_loader,
        n_epochs: int = 100,
        device: str = 'cuda',
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        patience: int = 20,
        save_dir: str = "./models/bacterial_cnn",
        model_name: str = "bacterial_cnn",
        unfreeze_epoch: int = 10  # New option to unfreeze backbone
    ) -> dict:
        """
        Train the CNN model for bacterial classification.
        
        Args:
            model: BacterialCNN model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            n_epochs: Maximum number of epochs
            device: 'cpu' or 'cuda'
            learning_rate: Initial learning rate
            weight_decay: Weight decay for regularization
            patience: Patience for early stopping
            save_dir: Save directory
            model_name: Model name
            unfreeze_epoch: Epoch from which to unfreeze backbone (0 = never, -1 = always unfrozen)
            
        Returns:
            Training history
        """
        from tqdm import tqdm
        import os
        from pathlib import Path
        
        print("\n" + "="*80)
        print("🚀 STARTING CNN TRAINING")
        print("="*80)
        
        # Convert device to string if it's a torch.device object
        if isinstance(device, torch.device):
            device_str = str(device)
        else:
            device_str = device
        
        model = model.to(device)
        
        # Verify model is on GPU
        print(f"✅ Model transferred to: {device_str}")
        if device_str == 'cuda' or (hasattr(device, 'type') and device.type == 'cuda'):
            print(f"   GPU Memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
            print(f"   GPU Memory reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        
        # Loss with Label Smoothing to improve generalization
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Scheduler with Cosine Annealing + ReduceLROnPlateau
        # Cosine for smooth decay, ReduceLR for plateau
        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=n_epochs,
            eta_min=learning_rate * 0.01
        )
        scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=8
        )
        
        # History
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'test_loss': [],
            'test_acc': [],
            'learning_rates': []
        }
        
        best_val_acc = 0.0
        best_epoch = 0
        patience_counter = 0
        
        for epoch in range(n_epochs):
            # ========== PROGRESSIVE BACKBONE UNFREEZING ==========
            if unfreeze_epoch > 0 and epoch == unfreeze_epoch:
                print(f"\n🔥 UNFREEZING BACKBONE at epoch {epoch+1}")
                model.unfreeze_backbone()
                # Reduce learning rate for fine-tuning
                for param_group in optimizer.param_groups:
                    param_group['lr'] = learning_rate * 0.1
                print(f"   Learning rate reduced to: {optimizer.param_groups[0]['lr']:.6f}")
            
            # ========== TRAINING ==========
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            # Check GPU on first epoch
            if epoch == 0:
                print(f"\n🔍 GPU verification (first epoch)...")
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs} - Train", leave=False)
            
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(device)
                labels = labels.to(device)
                
                # Check GPU on first batch
                if epoch == 0 and batch_idx == 0:
                    print(f"   Images on: {images.device}")
                    print(f"   Labels on: {labels.device}")
                    if images.device.type == 'cuda':
                        print(f"   ✅ Data successfully transferred to GPU!")
                        print(f"   GPU Memory after transfer: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * correct / total:.2f}%'
                })
            
            train_loss = running_loss / total
            train_acc = 100 * correct / total
            
            # ========== VALIDATION ==========
            model.eval()
            running_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    running_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            val_loss = running_loss / total
            val_acc = 100 * correct / total
            
            # ========== TEST ==========
            running_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for batch_x, batch_y in test_loader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    
                    logits = model(batch_x)
                    loss = criterion(logits, batch_y)
                    
                    running_loss += loss.item() * batch_x.size(0)
                    predictions = torch.argmax(logits, dim=1)
                    correct += (predictions == batch_y).sum().item()
                    total += batch_y.size(0)
            
            test_loss = running_loss / total
            test_acc = 100 * correct / total

            # Update schedulers
            scheduler_cosine.step()
            scheduler_plateau.step(val_acc)
            current_lr = optimizer.param_groups[0]['lr']
            
            # History
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['test_loss'].append(test_loss)
            history['test_acc'].append(test_acc)
            history['learning_rates'].append(current_lr)
            
            # Display
            print(f"\n📊 Epoch {epoch + 1}/{n_epochs}")
            print(f"   Train : Loss = {train_loss:.4f}, Acc = {train_acc:.2f}%")
            print(f"   Val   : Loss = {val_loss:.4f}, Acc = {val_acc:.2f}%")
            print(f"   Test  : Loss = {test_loss:.4f}, Acc = {test_acc:.2f}%")
            print(f"   LR    : {current_lr:.6f}")
            
            # Early stopping and saving
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0
                
                # Metadata
                model_metadata = {
                    'model_type': model.__class__.__name__,
                    'architecture': model.architecture,
                    'num_classes': model.num_classes,
                    'dropout': model.dropout,
                    'total_parameters': model.count_parameters()
                }

                # Save best model
                save_path = Path(save_dir)
                save_path.mkdir(parents=True, exist_ok=True)
                
                model_path = save_path / f'{model_name}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'history': history,
                    'metadata': model_metadata
                }, model_path)
                
                print(f"   ✅ New best model saved! Val Acc = {val_acc:.2f}%")
            else:
                patience_counter += 1
                print(f"   ⏳ Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"\n🛑 Early stopping at epoch {epoch + 1}")
                print(f"   Best Val Acc: {best_val_acc:.2f}% (epoch {best_epoch + 1})")
                break
        
        print("\n" + "="*80)
        print("🎉 TRAINING COMPLETE")
        print("="*80)
        print(f"Best Val Acc: {best_val_acc:.2f}% (epoch {best_epoch + 1})")
        print("="*80)
        
        return history
    
    @staticmethod
    def save_model(
        model: nn.Module,
        save_dir: str,
        model_name: str,
        metadata: dict = None
    ) -> dict:
        """
        Save model with metadata.
        
        Args:
            model: BacterialCNN model
            save_dir: Save directory
            model_name: Model name
            metadata: Additional metadata
            
        Returns:
            Paths to saved files
        """
        from pathlib import Path
        import json
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Metadata
        model_metadata = {
            'model_type': 'BacterialCNN',
            'architecture': model.architecture,
            'num_classes': model.num_classes,
            'dropout': model.dropout,
            'total_parameters': model.count_parameters()
        }
        
        if metadata:
            model_metadata.update(metadata)
        
        # Save model
        model_path = save_path / f'{model_name}.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'metadata': model_metadata
        }, model_path)
        
        # Save JSON metadata
        metadata_path = save_path / f'{model_name}_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2)
        
        print(f"\n💾 Model saved:")
        print(f"   Model    : {model_path}")
        print(f"   Metadata : {metadata_path}")
        
        return {
            'model': str(model_path),
            'metadata': str(metadata_path)
        }
    
    @staticmethod
    def load_model(
        model_path: str,
        device: str = 'cpu'
    ) -> nn.Module:
        """
        Load a saved model.
        
        Args:
            model_path: Path to .pth file
            device: Device ('cpu' or 'cuda')
            
        Returns:
            Loaded model
        """
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        metadata = checkpoint['metadata']
        
        print(f"\n📂 Loading model: {model_path}")
        print(f"   Architecture : {metadata['architecture']}")
        print(f"   Classes      : {metadata['num_classes']}")
        print(f"   Parameters   : {metadata['total_parameters']:,}")
        
        # Create model
        model = BacterialCNN(
            num_classes=metadata['num_classes'],
            pretrained=False,
            architecture=metadata['architecture'],
            dropout=metadata['dropout']
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        print(f"✅ Model loaded successfully on {device}")
        
        return model
    
    @staticmethod
    def plot_history(history: dict, save_path: str):
        """
        Plot training curves.
        
        Args:
            history: Training history
            save_path: Save path
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Loss
        axes[0].plot(history['train_loss'], label='Train Loss', marker='o', markersize=3)
        axes[0].plot(history['val_loss'], label='Val Loss', marker='s', markersize=3)
        axes[0].plot(history['test_loss'], label='Test Loss', marker='^', markersize=3)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Evolution')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[1].plot(history['train_acc'], label='Train Acc', marker='o', markersize=3)
        axes[1].plot(history['val_acc'], label='Val Acc', marker='s', markersize=3)
        axes[1].plot(history['test_acc'], label='Test Acc', marker='^', markersize=3)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Accuracy Evolution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Learning Rate
        axes[2].plot(history['learning_rates'], marker='o', markersize=3)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Curves saved: {save_path}")
