"""
Module de prétraitement d'images pour la classification bactérienne.
Gère le chargement d'images TIF, le redimensionnement, l'augmentation et la normalisation.
"""

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ImagePreprocessor:
    """
    Classe pour le prétraitement d'images microscopiques de bactéries.
    Support spécial pour les fichiers TIF/TIFF.
    """
    
    def __init__(self, image_size=224, normalize=True, augment=False):
        """
        Args:
            image_size (int): Taille cible des images (carré)
            normalize (bool): Normaliser avec mean/std ImageNet
            augment (bool): Appliquer l'augmentation de données
        """
        self.image_size = image_size
        self.normalize = normalize
        self.augment = augment
        
        # Mean et std d'ImageNet (standard pour transfer learning)
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
        # Transformations de base (toujours appliquées)
        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        
        # Transformation avec normalisation
        if normalize:
            self.base_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std)
            ])
        
        # Augmentation MODÉRÉE et réaliste (évite l'overfitting)
        # Focus sur transformations que les vraies images peuvent avoir
        self.augmentation_transform = A.Compose([
            A.Resize(image_size, image_size),
            
            # Transformations géométriques simples (orientations réalistes)
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # ✅ REFLECT évite les bandes noires en réfléchissant les bords
            A.Rotate(limit=45, p=0.4, border_mode=cv2.BORDER_REFLECT_101),
            
            # Transformations d'échelle légères
            A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.15, rotate_limit=0, p=0.4, border_mode=cv2.BORDER_REFLECT_101),
            
            # Ajustements d'illumination LÉGERS (variations microscopiques)
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.RandomGamma(gamma_limit=(90, 110), p=0.3),
            
            # Variations de couleur subtiles
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.4),
            
            # Bruit et flou TRÈS LÉGERS (artefacts d'acquisition réalistes)
            A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),
            A.GaussianBlur(blur_limit=(3, 3), p=0.15),
            
            # RETIRER les transformations agressives :
            # - ElasticTransform (déformations non réalistes)
            # - OpticalDistortion (artefacts artificiels)
            # - GridDistortion (déformations non naturelles)
            # - CLAHE (trop agressif)
            # - MedianBlur (change trop la texture)
            
            # Normalisation finale
            A.Normalize(mean=self.mean, std=self.std) if normalize else A.NoOp(),
            ToTensorV2(),
        ])
        
    def load_image(self, image_path):
        """
        Charge une image depuis le disque (supporte TIF/TIFF).
        
        Args:
            image_path (str): Chemin vers l'image
            
        Returns:
            PIL.Image: Image chargée en RGB
        """
        # Charger avec PIL (supporte TIF)
        image = Image.open(image_path)
        
        # Convertir en RGB si nécessaire
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return image
    
    def preprocess(self, image, use_augmentation=None):
        """
        Prétraite une image.
        
        Args:
            image (PIL.Image or np.ndarray or str): Image à prétraiter ou chemin
            use_augmentation (bool): Forcer l'utilisation de l'augmentation (None = auto)
            
        Returns:
            torch.Tensor: Image prétraitée [C, H, W]
        """
        # Si c'est un chemin, charger l'image
        if isinstance(image, str):
            image = self.load_image(image)
        
        if use_augmentation is None:
            use_augmentation = self.augment
        
        if use_augmentation:
            # Convertir PIL en numpy si nécessaire
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Appliquer l'augmentation
            augmented = self.augmentation_transform(image=image)
            return augmented['image']
        else:
            # Transformations de base
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            
            return self.base_transform(image)
    
    def preprocess_batch(self, images, use_augmentation=None):
        """
        Prétraite un batch d'images.
        
        Args:
            images (list): Liste d'images (PIL.Image ou np.ndarray)
            use_augmentation (bool): Forcer l'utilisation de l'augmentation
            
        Returns:
            torch.Tensor: Batch d'images prétraitées [B, C, H, W]
        """
        preprocessed = [self.preprocess(img, use_augmentation) for img in images]
        return torch.stack(preprocessed)
    
    def denormalize(self, tensor):
        """
        Dénormalise un tenseur pour visualisation.
        
        Args:
            tensor (torch.Tensor): Tenseur normalisé [C, H, W] ou [B, C, H, W]
            
        Returns:
            torch.Tensor: Tenseur dénormalisé
        """
        if not self.normalize:
            return tensor
        
        mean = torch.tensor(self.mean).view(-1, 1, 1)
        std = torch.tensor(self.std).view(-1, 1, 1)
        
        if tensor.dim() == 4:  # Batch
            mean = mean.unsqueeze(0)
            std = std.unsqueeze(0)
        
        return tensor * std + mean
    
    def tensor_to_image(self, tensor):
        """
        Convertit un tenseur en image numpy pour visualisation.
        
        Args:
            tensor (torch.Tensor): Tenseur [C, H, W]
            
        Returns:
            np.ndarray: Image RGB [H, W, C] en uint8
        """
        # Dénormaliser si nécessaire
        tensor = self.denormalize(tensor)
        
        # Convertir en numpy
        img = tensor.cpu().numpy()
        
        # Transposer de [C, H, W] à [H, W, C]
        img = np.transpose(img, (1, 2, 0))
        
        # Clipper entre 0 et 1
        img = np.clip(img, 0, 1)
        
        # Convertir en uint8
        img = (img * 255).astype(np.uint8)
        
        return img