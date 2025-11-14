"""
🎯 CNN PREDICTION SCRIPT FOR BACTERIAL SPECIES CLASSIFICATION
==============================================================

Script to make predictions on bacterial species images
with a trained CNN model.

USAGE COMMAND:
--------------
# Prediction on a single image
python scripts/predict_cnn_script.py \
    --model models/bacterial_cnn/bacterial_cnn.pth \
    --image test_image.tif

# Top-3 prediction with visualization
python scripts/predict_cnn_script.py \
    --model models/bacterial_cnn/bacterial_cnn.pth \
    --image test_image.tif \
    --top_k 3 \
    --output prediction_result.png

# Batch prediction on a folder
python scripts/predict_cnn_script.py \
    --model models/bacterial_cnn/bacterial_cnn.pth \
    --image_dir test_images/ \
    --save_json results.json
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from classes.BacterialCNN import BacterialCNN, ModelManager
from classes.ImagePreprocessor import ImagePreprocessor


def load_model_with_metadata(model_path, metadata_path, device):
    """
    Loads a trained model with metadata.
    DEPRECATED: Use ModelManager.load_model() instead.
    
    Args:
        model_path: Path to .pth file
        metadata_path: Path to metadata.json file
        device: PyTorch device
        
    Returns:
        model: Loaded model
        metadata: Model metadata
    """
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print("\n📄 Model metadata:")
    print(f"   Architecture  : {metadata['architecture']}")
    print(f"   Classes       : {metadata['num_classes']}")
    print(f"   Best Val Acc  : {metadata.get('best_val_acc', 'N/A')}")
    print(f"   Date          : {metadata.get('date', 'N/A')}")
    
    # Use ModelManager to load
    model = ModelManager.load_model(model_path, device)
    
    return model, metadata


def predict_image(model, image_path, preprocessor, device, class_names, top_k=3):
    """
    Predicts the class of an image with Top-K predictions.
    
    Args:
        model: PyTorch model
        image_path: Path to image
        preprocessor: Image preprocessor
        device: PyTorch device
        class_names: Class names
        top_k: Number of predictions to return
        
    Returns:
        dict: Prediction results with Top-K
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = preprocessor.preprocess(image, use_augmentation=False)
    image_tensor = image_tensor.unsqueeze(0).to(device)  # Add batch dimension
    
    # Prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        
        # Top-K predictions
        top_probs, top_indices = torch.topk(probabilities[0], k=min(top_k, len(class_names)))
        
    results = {
        'predicted_class': class_names[top_indices[0].item()],
        'predicted_index': top_indices[0].item(),
        'confidence': top_probs[0].item(),
        'top_k_predictions': [
            {
                'class': class_names[idx.item()],
                'index': idx.item(),
                'probability': prob.item()
            }
            for prob, idx in zip(top_probs, top_indices)
        ],
        'all_probabilities': {
            class_names[i]: probabilities[0][i].item() 
            for i in range(len(class_names))
        }
    }
    
    return results, image


def visualize_prediction(image, results, save_path=None, top_k=3):
    """
    Visualizes the prediction with Top-K.
    
    Args:
        image: PIL Image
        results: Prediction results
        save_path: Path to save visualization
        top_k: Number of predictions to display
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Display image
    ax1.imshow(image)
    ax1.axis('off')
    ax1.set_title('Analyzed Image', fontsize=14, fontweight='bold')
    
    # Display Top-K probabilities
    top_k_data = results['top_k_predictions'][:top_k]
    classes = [pred['class'] for pred in top_k_data]
    probs = [pred['probability'] for pred in top_k_data]
    colors = ['green' if i == 0 else 'lightblue' for i in range(len(classes))]
    
    # Truncate long names for display
    display_classes = [cls[:20] + '...' if len(cls) > 20 else cls for cls in classes]
    
    ax2.barh(display_classes, probs, color=colors)
    ax2.set_xlabel('Probability', fontsize=12)
    ax2.set_xlim([0, 1])
    ax2.set_title(f"Top-{top_k} Predictions\nBest: {results['predicted_class'][:30]} ({results['confidence']:.2%})", 
                 fontsize=12, fontweight='bold')
    
    # Add values on bars
    for i, (cls, prob) in enumerate(zip(display_classes, probs)):
        ax2.text(prob + 0.02, i, f'{prob:.2%}', va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n💾 Visualization saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


def batch_predict(model, image_dir, preprocessor, device, class_names, top_k=3):
    """
    Predicts on a batch of images.
    
    Args:
        model: PyTorch model
        image_dir: Directory containing images
        preprocessor: Image preprocessor
        device: PyTorch device
        class_names: Class names
        top_k: Number of predictions per image
        
    Returns:
        list: List of results
    """
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_files = [f for f in os.listdir(image_dir) 
                   if os.path.splitext(f)[1].lower() in image_extensions]
    
    print(f"\n🔍 Processing {len(image_files)} images...")
    
    all_results = []
    
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        
        try:
            results, _ = predict_image(model, img_path, preprocessor, device, class_names, top_k)
            results['filename'] = img_file
            all_results.append(results)
            
            # Display Top-3
            top3_str = ' | '.join([f"{p['class'][:15]}: {p['probability']:.1%}" 
                                   for p in results['top_k_predictions'][:3]])
            print(f"   {img_file}: {top3_str}")
        
        except Exception as e:
            print(f"   ❌ Error with {img_file}: {e}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Bacterial species prediction with CNN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage examples:
---------------
# Simple prediction
python scripts/predict_cnn_script.py --model models/bacterial_cnn/bacterial_cnn.pth --image test.tif

# Top-3 prediction with visualization
python scripts/predict_cnn_script.py --model models/bacterial_cnn/bacterial_cnn.pth --image test.tif --top_k 3 --output result.png

# Batch prediction
python scripts/predict_cnn_script.py --model models/bacterial_cnn/bacterial_cnn.pth --image_dir test_images/ --save_json results.json
        """
    )
    
    parser.add_argument('--model', type=str, required=True,
                        help="Path to model (.pth)")
    parser.add_argument('--image', type=str, default=None,
                        help="Path to image to predict")
    parser.add_argument('--image_dir', type=str, default=None,
                        help="Directory of images to predict in batch")
    parser.add_argument('--top_k', type=int, default=3,
                        help="Number of Top-K predictions to display (default: 3)")
    parser.add_argument('--output', type=str, default='prediction_result.png',
                        help="Output path for visualization")
    parser.add_argument('--save_json', type=str, default=None,
                        help="Save results to JSON")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🎯 BACTERIAL SPECIES PREDICTION WITH CNN")
    print("="*80)
    
    # Check arguments
    if args.image is None and args.image_dir is None:
        parser.error("❌ Specify --image or --image_dir")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Find metadata file
    model_dir = os.path.dirname(args.model)
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    metadata_path = os.path.join(model_dir, f'{model_name}_metadata.json')
    
    if not os.path.exists(metadata_path):
        print(f"\n⚠️  Warning: Metadata not found at {metadata_path}")
        print("Cannot load model without metadata!")
        return
    
    # Load model with ModelManager
    model, metadata = load_model_with_metadata(args.model, metadata_path, device)
    
    # Create preprocessor
    image_size = metadata.get('image_size', 224)
    preprocessor = ImagePreprocessor(image_size=image_size,
                                    normalize=True, augment=False)
    
    # Class names
    class_names = metadata.get('class_names', [f'species_{i}' for i in range(metadata['num_classes'])])
    
    print(f"\n📊 Number of classes: {len(class_names)}")
    
    # Prediction on single image
    if args.image:
        print(f"\n🔍 Analyzing image: {args.image}")
        
        results, image = predict_image(model, args.image, preprocessor, device, class_names, args.top_k)
        
        print("\n" + "=" * 80)
        print("📊 PREDICTION RESULTS")
        print("=" * 80)
        print(f"\n🥇 Best prediction:")
        print(f"   Species    : {results['predicted_class']}")
        print(f"   Confidence : {results['confidence']:.2%}")
        
        print(f"\n📈 Top-{args.top_k} predictions:")
        for i, pred in enumerate(results['top_k_predictions'], 1):
            print(f"   {i}. {pred['class']:<30s} - {pred['probability']:.2%}")
        
        # Visualize
        visualize_prediction(image, results, save_path=args.output, top_k=args.top_k)
        
        # Save to JSON if requested
        if args.save_json:
            with open(args.save_json, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n💾 Results saved: {args.save_json}")
    
    # Batch prediction
    elif args.image_dir:
        all_results = batch_predict(model, args.image_dir, preprocessor, device, class_names, args.top_k)
        
        # Statistics
        print("\n" + "=" * 80)
        print("📊 STATISTICS")
        print("=" * 80)
        print(f"Total images: {len(all_results)}")
        
        # Count predictions per species
        species_counts = {}
        for r in all_results:
            species = r['predicted_class']
            species_counts[species] = species_counts.get(species, 0) + 1
        
        print(f"\nPrediction distribution (Top-3):")
        for species, count in sorted(species_counts.items(), key=lambda x: x[1], reverse=True)[:3]:
            print(f"   {species}: {count} images ({100*count/len(all_results):.1f}%)")
        
        # Save to JSON
        if args.save_json:
            with open(args.save_json, 'w') as f:
                json.dump(all_results, f, indent=2)
            print(f"\n💾 Results saved: {args.save_json}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
