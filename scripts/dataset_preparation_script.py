"""
DIBaS dataset preparation script for bacterial species classification.
Organizes raw data (33 species) into train/val/test structure.
Supports offline data augmentation to multiply the dataset.
"""

import os
import argparse
import shutil
from pathlib import Path
import random
from tqdm import tqdm
import json
from PIL import Image, UnidentifiedImageError
import warnings
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


def validate_image(image_path):
    """
    Validates that an image can be opened and read correctly.
    
    Args:
        image_path (str): Path to image
        
    Returns:
        bool: True if image is valid, False otherwise
    """
    try:
        # Temporarily suppress warnings for truncated images
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(image_path) as img:
                # Actually load the image (not just metadata)
                img.load()
                # Check that image has valid size
                if img.size[0] == 0 or img.size[1] == 0:
                    return False
                return True
    except (OSError, UnidentifiedImageError, Exception) as e:
        return False


def create_augmentation_pipeline(intensity='medium'):
    """
    Creates a REALISTIC data augmentation pipeline for microscopic images.
    
    ⚠️  VERSION V2 - MODERATE AND REALISTIC AUGMENTATION
    Avoids aggressive transformations that create unnatural artifacts.
    
    Args:
        intensity (str): Augmentation intensity ('light', 'medium', 'strong')
        
    Returns:
        albumentations.Compose: Augmentation pipeline
    """
    if intensity == 'light':
        # Minimal augmentation - only simple geometric transformations
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        ])
    
    elif intensity == 'medium':
        # Moderate augmentation - RECOMMENDED for bacterial microscopy
        # Realistic transformations that can occur naturally
        return A.Compose([
            # Simple geometric transformations (realistic orientations)
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # ✅ REFLECT avoids black bands by reflecting edges
            A.Rotate(limit=45, p=0.4, border_mode=cv2.BORDER_REFLECT_101),
            
            # Slight scale transformations
            A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.15, rotate_limit=0, p=0.4, border_mode=cv2.BORDER_REFLECT_101),
            
            # LIGHT illumination adjustments (realistic microscopic variations)
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.RandomGamma(gamma_limit=(90, 110), p=0.3),
            
            # Subtle color variations (microscopic staining)
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.4),
            
            # VERY LIGHT noise and blur (realistic acquisition artifacts)
            A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),
            A.GaussianBlur(blur_limit=(3, 3), p=0.15),
        ])
    
    elif intensity == 'strong':
        # Strong but ALWAYS REALISTIC augmentation
        # No extreme transformations that create artificial artifacts
        return A.Compose([
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # ✅ REFLECT avoids black bands
            A.Rotate(limit=60, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            
            # Scale transformations
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=0, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            
            # Illumination adjustments (more pronounced but realistic)
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
            A.RandomGamma(gamma_limit=(85, 115), p=0.4),
            
            # Color variations
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.5),
            
            # Light noise and blur
            A.GaussNoise(var_limit=(5.0, 25.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            
            # ❌ REMOVED: ElasticTransform, OpticalDistortion, GridDistortion, CLAHE
            # These transformations create UNREALISTIC artifacts
        ])
    
    else:
        raise ValueError(f"Intensity '{intensity}' not supported. Choose: 'light', 'medium', 'strong'")


def augment_image(image_path, output_dir, n_augmentations, augmentation_pipeline, base_name):
    """
    Generates augmented versions of an image.
    
    Args:
        image_path (str): Source image path
        output_dir (str): Output directory
        n_augmentations (int): Number of augmented images to generate
        augmentation_pipeline: Albumentations augmentation pipeline
        base_name (str): Base name for generated files
        
    Returns:
        int: Number of successfully generated images
    """
    try:
        # Load image
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image_np = np.array(image)
        
        # Save original image
        original_name = f"{base_name}_orig.jpg"
        original_path = os.path.join(output_dir, original_name)
        image.save(original_path, quality=95)
        
        generated = 1  # Count original
        
        # Generate augmented versions
        for i in range(n_augmentations):
            try:
                # Apply augmentation
                augmented = augmentation_pipeline(image=image_np)
                augmented_image = augmented['image']
                
                # Save
                aug_name = f"{base_name}_aug{i+1}.jpg"
                aug_path = os.path.join(output_dir, aug_name)
                
                # Convert numpy to PIL to save
                augmented_pil = Image.fromarray(augmented_image)
                augmented_pil.save(aug_path, quality=95)
                
                generated += 1
            except Exception as e:
                continue
        
        return generated
        
    except Exception as e:
        return 0



def create_directory_structure(output_dir, classes):
    """
    Creates directory structure for the dataset.
    
    Args:
        output_dir (str): Output directory
        classes (list): List of class names (species)
    """
    splits = ['train', 'val', 'test']
    
    for split in splits:
        for cls in classes:
            path = os.path.join(output_dir, split, cls)
            os.makedirs(path, exist_ok=True)
    
    print(f"Structure created for {len(classes)} species in {output_dir}")


def split_dataset(input_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42, 
                  augment_train=False, n_augmentations=5, augmentation_intensity='medium'):
    """
    Splits DIBaS dataset into train/val/test sets.
    Supports data augmentation for training set.
    
    Args:
        input_dir (str): Directory containing raw data (folders by species)
        output_dir (str): Output directory
        train_ratio (float): Training data proportion
        val_ratio (float): Validation data proportion
        test_ratio (float): Test data proportion
        seed (int): Seed for reproducibility
        augment_train (bool): Enable data augmentation for training
        n_augmentations (int): Number of augmented images per source image
        augmentation_intensity (str): Augmentation intensity ('light', 'medium', 'strong')
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    random.seed(seed)
    
    # Create augmentation pipeline if needed
    augmentation_pipeline = None
    if augment_train:
        print(f"\n🔄 Augmentation mode enabled: {n_augmentations} images per source (intensity: {augmentation_intensity})")
        augmentation_pipeline = create_augmentation_pipeline(augmentation_intensity)
    
    # Automatically detect all classes (species)
    classes = [d for d in os.listdir(input_dir) 
               if os.path.isdir(os.path.join(input_dir, d)) and not d.startswith('.')]
    
    if len(classes) == 0:
        print(f"Error: No species folder found in {input_dir}")
        return None
    
    print(f"\n{len(classes)} bacterial species detected:")
    for cls in sorted(classes):
        print(f"  - {cls}")
    
    # Create output structure
    create_directory_structure(output_dir, classes)
    
    stats = {}
    total_images = 0
    total_valid = 0
    total_invalid = 0
    total_augmented = 0
    
    for cls in classes:
        cls_dir = os.path.join(input_dir, cls)
        
        # List all image files (including TIF)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        all_images = [f for f in os.listdir(cls_dir) 
                      if os.path.isfile(os.path.join(cls_dir, f)) 
                      and os.path.splitext(f)[1].lower() in image_extensions]
        
        if len(all_images) == 0:
            print(f"\nWarning: No images in '{cls}', skipped.")
            continue
        
        print(f"\n'{cls}': {len(all_images)} images found")
        
        # Validate images
        valid_images = []
        invalid_images = []
        
        print(f"  Validating images...")
        for img_name in tqdm(all_images, desc=f"Validation {cls}", leave=False):
            img_path = os.path.join(cls_dir, img_name)
            if validate_image(img_path):
                valid_images.append(img_name)
            else:
                invalid_images.append(img_name)
        
        if len(invalid_images) > 0:
            print(f"  ⚠️  {len(invalid_images)} corrupted image(s) skipped")
            for invalid_img in invalid_images[:3]:  # Show first 3
                print(f"     - {invalid_img}")
            if len(invalid_images) > 3:
                print(f"     ... and {len(invalid_images) - 3} other(s)")
        
        if len(valid_images) == 0:
            print(f"  ❌ No valid images in '{cls}', skipped.")
            continue
        
        print(f"  ✅ {len(valid_images)} valid images")
        total_images += len(all_images)
        total_valid += len(valid_images)
        total_invalid += len(invalid_images)
        
        # Shuffle valid images
        images = valid_images
        random.shuffle(images)
        
        # Calculate splits
        n_train = int(len(images) * train_ratio)
        n_val = int(len(images) * val_ratio)
        n_test = len(images) - n_train - n_val
        
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        # Copy val and test normally (without augmentation)
        for split_name, split_images in [('val', val_images), ('test', test_images)]:
            for img_name in tqdm(split_images, desc=f"Copy {cls}/{split_name}", leave=False):
                src = os.path.join(cls_dir, img_name)
                dst = os.path.join(output_dir, split_name, cls, img_name)
                shutil.copy2(src, dst)
        
        # Process training set with or without augmentation
        train_output_dir = os.path.join(output_dir, 'train', cls)
        
        if augment_train and augmentation_pipeline:
            print(f"  🔄 Augmenting training set...")
            generated_count = 0
            
            for idx, img_name in enumerate(tqdm(train_images, desc=f"Augmentation {cls}/train", leave=False)):
                src = os.path.join(cls_dir, img_name)
                base_name = f"{cls}_{idx:04d}"
                
                # Generate augmented versions
                n_generated = augment_image(
                    image_path=src,
                    output_dir=train_output_dir,
                    n_augmentations=n_augmentations,
                    augmentation_pipeline=augmentation_pipeline,
                    base_name=base_name
                )
                generated_count += n_generated
            
            print(f"  ✅ Train: {len(train_images)} sources → {generated_count} total images (x{generated_count/len(train_images):.1f})")
            total_augmented += generated_count
            
            stats[cls] = {
                'total': len(images),
                'train_sources': len(train_images),
                'train_augmented': generated_count,
                'val': len(val_images),
                'test': len(test_images)
            }
        else:
            # Simple copy without augmentation
            for img_name in tqdm(train_images, desc=f"Copy {cls}/train", leave=False):
                src = os.path.join(cls_dir, img_name)
                dst = os.path.join(train_output_dir, img_name)
                shutil.copy2(src, dst)
            
            print(f"  Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")
            
            stats[cls] = {
                'total': len(images),
                'train': len(train_images),
                'val': len(val_images),
                'test': len(test_images)
            }
    
    # Save statistics
    stats_path = os.path.join(output_dir, 'dataset_stats.json')
    stats_summary = {
        'classes': stats,
        'augmentation': {
            'enabled': augment_train,
            'n_augmentations': n_augmentations if augment_train else 0,
            'intensity': augmentation_intensity if augment_train else None,
            'total_augmented_images': total_augmented
        }
    }
    with open(stats_path, 'w') as f:
        json.dump(stats_summary, f, indent=4)
    
    print(f"\nStatistics saved in {stats_path}")
    print("\n" + "=" * 60)
    print("📊 PREPARATION SUMMARY")
    print("=" * 60)
    print(f"Total images detected : {total_images}")
    print(f"Valid images          : {total_valid} ✅")
    print(f"Corrupted images      : {total_invalid} ❌")
    print(f"Success rate          : {100 * total_valid / total_images:.1f}%")
    if augment_train:
        print(f"\n🔄 DATA AUGMENTATION:")
        print(f"Training images generated : {total_augmented}")
        print(f"Multiplication factor     : x{n_augmentations + 1}")
    print("=" * 60)
    print("\nDataset preparation completed!")
    
    return stats


def verify_dataset(dataset_dir):
    """
    Verifies the integrity of the prepared dataset.
    
    Args:
        dataset_dir (str): Dataset directory
    """
    print("\n=== Dataset Verification ===")
    
    splits = ['train', 'val', 'test']
    
    # Detect classes in dataset
    train_dir = os.path.join(dataset_dir, 'train')
    if not os.path.exists(train_dir):
        print("Error: Train directory not found!")
        return
    
    classes = [d for d in os.listdir(train_dir) 
               if os.path.isdir(os.path.join(train_dir, d))]
    
    print(f"\n{len(classes)} species detected")
    
    total_images = 0
    
    for split in splits:
        print(f"\n{split.upper()}:")
        split_total = 0
        
        for cls in sorted(classes):
            cls_dir = os.path.join(dataset_dir, split, cls)
            
            if os.path.exists(cls_dir):
                n_images = len([f for f in os.listdir(cls_dir) 
                               if os.path.isfile(os.path.join(cls_dir, f))])
                if n_images > 0:
                    print(f"  {cls}: {n_images} images")
                split_total += n_images
            else:
                print(f"  {cls}: Missing folder!")
        
        print(f"  Total {split}: {split_total}")
        total_images += split_total
    
    print(f"\nGrand total: {total_images} images")
    print(f"Average per species: {total_images / len(classes):.1f} images")


def main():
    """
    Dataset preparation script with REALISTIC augmentation.
    
    - Moderate and realistic augmentation (avoids artificial artifacts)
    - Rotations limited to ±45-60° (instead of 180°)
    
    RECOMMENDED USAGE EXAMPLES:
    ---------------------------
    
    # 1. RECOMMENDED - Moderate augmentation (balance realism/diversity)
    python scripts/dataset_preparation_script.py --input datasets/DIBaS_Bacterial_Colony_Dataset --output datasets/processed --augment --n_augmentations 5 --augmentation_intensity medium
    
    # 2. CONSERVATIVE - Light augmentation (minimal transformations)
    python scripts/dataset_preparation_script.py --input datasets/DIBaS_Bacterial_Colony_Dataset --output datasets/processed_light --augment --n_augmentations 3 --augmentation_intensity light
    
    # 3. AGGRESSIVE - Strong augmentation but ALWAYS realistic
    python scripts/dataset_preparation_script.py --input datasets/DIBaS_Bacterial_Colony_Dataset --output datasets/processed_strong --augment --n_augmentations 7 --augmentation_intensity strong
    
    # 4. NO AUGMENTATION - Raw data only
    python scripts/dataset_preparation_script.py --input datasets/DIBaS_Bacterial_Colony_Dataset --output datasets/processed_raw --train_ratio 0.7 --val_ratio 0.20 --test_ratio 0.10
    
    NOTES:
    ------
    - 'medium' is the best compromise for most cases
    - With 5 augmentations: 14 source images → ~90 train images (x6.4)
    """
    parser = argparse.ArgumentParser(description="DIBaS dataset preparation (33 bacterial species)")
    
    parser.add_argument('--input', type=str, required=True,
                        help="Directory containing DIBaS dataset (folders by species)")
    parser.add_argument('--output', type=str, required=True,
                        help="Output directory for organized dataset")
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help="Training data proportion (default: 0.7)")
    parser.add_argument('--val_ratio', type=float, default=0.20,
                        help="Validation data proportion (default: 0.20)")
    parser.add_argument('--test_ratio', type=float, default=0.10,
                        help="Test data proportion (default: 0.10)")
    parser.add_argument('--seed', type=int, default=42,
                        help="Seed for reproducibility (default: 42)")
    parser.add_argument('--verify', action='store_true',
                        help="Verify dataset after preparation")
    
    # Data augmentation
    parser.add_argument('--augment', action='store_true',
                        help="Enable data augmentation for training set")
    parser.add_argument('--n_augmentations', type=int, default=5,
                        help="Number of augmented images per source image (default: 5, total = 6x)")
    parser.add_argument('--augmentation_intensity', type=str, default='medium',
                        choices=['light', 'medium', 'strong'],
                        help="Augmentation intensity (default: medium) - 'strong' replaces old 'heavy'")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("DIBaS Dataset Preparation - Bacterial Species Classification")
    print("=" * 80)
    print(f"\nInput directory: {args.input}")
    print(f"Output directory: {args.output}")
    print(f"Ratios - Train: {args.train_ratio}, Val: {args.val_ratio}, Test: {args.test_ratio}")
    print(f"Seed: {args.seed}")
    
    if args.augment:
        print(f"\n🔄 Augmentation enabled:")
        print(f"   - {args.n_augmentations} augmentations per image")
        print(f"   - Intensity: {args.augmentation_intensity}")
        print(f"   - Multiplication factor: x{args.n_augmentations + 1}")
    
    # Check that input directory exists
    if not os.path.exists(args.input):
        print(f"\nError: Input directory {args.input} does not exist!")
        return
    
    # Split dataset
    stats = split_dataset(
        input_dir=args.input,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        augment_train=args.augment,
        n_augmentations=args.n_augmentations,
        augmentation_intensity=args.augmentation_intensity
    )
    
    # Verify if requested
    if args.verify:
        verify_dataset(args.output)
    
    print("\n" + "=" * 80)
    print("Preparation completed successfully!")
    if args.augment:
        print(f"\n💡 Augmented dataset ready for training!")
        print(f"   Restart training with the new dataset:")
        print(f"   python scripts/train_cnn_script.py --architecture efficientnet_b0 --batch_size 16 --epochs 100")
    print("=" * 80)


if __name__ == "__main__":
    main()
