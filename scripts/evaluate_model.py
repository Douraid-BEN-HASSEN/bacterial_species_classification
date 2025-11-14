"""
🎯 COMPLETE MODEL EVALUATION ON TEST SET
=========================================

This script evaluates a trained model on the test set and generates:
- Global accuracy
- Detailed classification report (precision, recall, F1)
- Confusion matrix
- Top-3 accuracy
- Error analysis
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from classes.BacterialCNN import ModelManager
from classes.ImagePreprocessor import ImagePreprocessor
from scripts.train_cnn_script import BacterialDataset


def evaluate_model(model, test_loader, device, class_names):
    """
    Evaluates the model on the test set.
    
    Returns:
        dict: Evaluation metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("\n🔍 Evaluation in progress...")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Test", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Top-3 accuracy
    top3_preds = np.argsort(all_probs, axis=1)[:, -3:]
    top3_correct = [label in preds for label, preds in zip(all_labels, top3_preds)]
    top3_acc = np.mean(top3_correct)
    
    # Top-5 accuracy
    top5_preds = np.argsort(all_probs, axis=1)[:, -5:]
    top5_correct = [label in preds for label, preds in zip(all_labels, top5_preds)]
    top5_acc = np.mean(top5_correct)
    
    return {
        'accuracy': accuracy,
        'top3_accuracy': top3_acc,
        'top5_accuracy': top5_acc,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'class_names': class_names
    }


def print_classification_report(results):
    """Displays detailed classification report."""
    print("\n" + "="*100)
    print("📊 DETAILED CLASSIFICATION REPORT")
    print("="*100)
    
    report = classification_report(
        results['labels'],
        results['predictions'],
        target_names=results['class_names'],
        digits=4
    )
    print(report)
    
    # Save as dict for JSON
    report_dict = classification_report(
        results['labels'],
        results['predictions'],
        target_names=results['class_names'],
        output_dict=True
    )
    
    return report_dict


def plot_confusion_matrix(results, save_path):
    """Generates and saves the confusion matrix."""
    cm = confusion_matrix(results['labels'], results['predictions'])
    
    # Large figure for 33 classes
    plt.figure(figsize=(24, 20))
    
    # Normalize matrix (as percentage)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                xticklabels=results['class_names'],
                yticklabels=results['class_names'],
                cbar_kws={'label': 'Prediction Rate'})
    
    plt.title('Normalized Confusion Matrix - Test Set', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Class', fontsize=14)
    plt.xlabel('Predicted Class', fontsize=14)
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Confusion matrix saved: {save_path}")
    plt.close()
    
    # Raw matrix (with numbers)
    plt.figure(figsize=(24, 20))
    label_images = "Number of images"
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=results['class_names'],
                yticklabels=results['class_names'],
                cbar_kws={'label': label_images})
    
    plt.title('Confusion Matrix (Absolute Values) - Test Set', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Class', fontsize=14)
    plt.xlabel('Predicted Class', fontsize=14)
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    
    plt.tight_layout()
    raw_path = save_path.replace('.png', '_raw.png')
    plt.savefig(raw_path, dpi=150, bbox_inches='tight')
    print(f"📊 Raw confusion matrix saved: {raw_path}")
    plt.close()
    
    return cm


def analyze_errors(results, cm):
    """Analyzes classification errors."""
    print("\n" + "="*100)
    print("🔍 ERROR ANALYSIS")
    print("="*100)
    
    # Classes with most errors
    errors_per_class = []
    for i in range(len(results['class_names'])):
        total = cm[i].sum()
        correct = cm[i, i]
        errors = total - correct
        error_rate = errors / total if total > 0 else 0
        errors_per_class.append({
            'class': results['class_names'][i],
            'errors': errors,
            'total': total,
            'error_rate': error_rate,
            'accuracy': correct / total if total > 0 else 0
        })
    
    # Sort by error rate
    errors_per_class.sort(key=lambda x: x['error_rate'], reverse=True)
    
    print("\n🔴 Top 10 classes with most errors:")
    print(f"{'Class':<35s} {'Errors':<10s} {'Total':<10s} {'Error rate':<15s} {'Accuracy':<10s}")
    print("-"*100)
    for i, err in enumerate(errors_per_class[:10], 1):
        print(f"{i:2d}. {err['class']:<32s} {err['errors']:>5d}      {err['total']:>5d}      "
              f"{err['error_rate']:>6.1%}          {err['accuracy']:>6.2%}")
    
    # Most confused class pairs
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    
    print("\n🔀 Top 10 most confused class pairs:")
    print(f"{'True Class':<35s} {'→ Predicted As':<35s} {'Occurrences':<15s}")
    print("-"*100)
    
    confusion_pairs = []
    for i in range(len(results['class_names'])):
        for j in range(len(results['class_names'])):
            if i != j and cm_no_diag[i, j] > 0:
                confusion_pairs.append((i, j, cm_no_diag[i, j]))
    
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    
    for i, (true_idx, pred_idx, count) in enumerate(confusion_pairs[:10], 1):
        true_class = results['class_names'][true_idx]
        pred_class = results['class_names'][pred_idx]
        print(f"{i:2d}. {true_class:<32s} → {pred_class:<32s} {count:>5d} times")
    
    return errors_per_class, confusion_pairs


def plot_per_class_accuracy(errors_per_class, save_path):
    """Plot accuracy per class."""
    # Sort by accuracy (worst to best)
    sorted_errors = sorted(errors_per_class, key=lambda x: x['accuracy'])
    
    classes = [e['class'][:20] for e in sorted_errors]  # Truncate long names
    accuracies = [e['accuracy'] for e in sorted_errors]
    
    # Colors: red for <80%, yellow 80-90%, green >90%
    colors = ['red' if acc < 0.8 else 'orange' if acc < 0.9 else 'green' 
              for acc in accuracies]
    
    plt.figure(figsize=(14, 18))
    plt.barh(classes, accuracies, color=colors, alpha=0.7)
    plt.xlabel('Accuracy', fontsize=12)
    plt.title('Accuracy per Class (Test Set)', fontsize=14, fontweight='bold')
    plt.xlim([0, 1.0])
    plt.axvline(x=0.9, color='green', linestyle='--', alpha=0.3, label='90%')
    plt.axvline(x=0.8, color='orange', linestyle='--', alpha=0.3, label='80%')
    plt.grid(axis='x', alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Per-class accuracies saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Complete model evaluation on test set")
    
    parser.add_argument('--model', type=str, required=True,
                        help="Path to model (.pth)")
    parser.add_argument('--data_dir', type=str, default='datasets/processed',
                        help="Dataset directory")
    parser.add_argument('--batch_size', type=int, default=32,
                        help="Batch size")
    parser.add_argument('--output_dir', type=str, default=None,
                        help="Output directory (default: same as model)")
    
    args = parser.parse_args()
    
    print("\n" + "="*100)
    print("🎯 COMPLETE MODEL EVALUATION - TEST SET")
    print("="*100)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Device: {device}")
    
    # Load metadata
    model_dir = os.path.dirname(args.model)
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    metadata_path = os.path.join(model_dir, f'{model_name}_metadata.json')
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"\n📄 Model: {model_name}")
    print(f"   Architecture: {metadata['architecture']}")
    print(f"   Best Val Acc: {metadata['best_val_acc']:.2f}%")
    
    # Load model
    model = ModelManager.load_model(args.model, device)
    
    # Create preprocessor
    image_size = metadata.get('image_size', 224)
    test_preprocessor = ImagePreprocessor(image_size=image_size, normalize=True, augment=False)
    
    # Load test set
    print(f"\n📁 Loading test set...")
    test_dataset = BacterialDataset(args.data_dir, test_preprocessor, 'test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    class_names = test_dataset.dataset.classes
    
    # Evaluate
    results = evaluate_model(model, test_loader, device, class_names)
    
    # Display main metrics
    print("\n" + "="*100)
    print("📊 GLOBAL RESULTS")
    print("="*100)
    print(f"\n{'Metric':<30s} {'Value':<15s}")
    print("-"*100)
    print(f"{'Test Accuracy':<30s} {results['accuracy']*100:>6.2f}%")
    print(f"{'Top-3 Accuracy':<30s} {results['top3_accuracy']*100:>6.2f}%")
    print(f"{'Top-5 Accuracy':<30s} {results['top5_accuracy']*100:>6.2f}%")
    num_samples = len(results['labels'])
    nb_images_label = "Number of images tested"
    print(f"{nb_images_label:<30s} {num_samples:>6d}")
    
    # Classification report
    report_dict = print_classification_report(results)
    
    # Determine output directory
    if args.output_dir is None:
        output_dir = model_dir
    else:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    # Confusion matrix
    cm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
    cm = plot_confusion_matrix(results, cm_path)
    
    # Analyze errors
    errors_per_class, confusion_pairs = analyze_errors(results, cm)
    
    # Per-class accuracy plot
    acc_path = os.path.join(output_dir, f'{model_name}_per_class_accuracy.png')
    plot_per_class_accuracy(errors_per_class, acc_path)
    
    # Save results to JSON
    # Convert errors_per_class for JSON (handle numpy types)
    errors_per_class_json = [
        {
            'class': e['class'],
            'errors': int(e['errors']),
            'total': int(e['total']),
            'error_rate': float(e['error_rate']),
            'accuracy': float(e['accuracy'])
        }
        for e in errors_per_class
    ]
    
    results_json = {
        'model_name': model_name,
        'test_accuracy': float(results['accuracy']),
        'top3_accuracy': float(results['top3_accuracy']),
        'top5_accuracy': float(results['top5_accuracy']),
        'num_samples': int(len(results['labels'])),
        'classification_report': report_dict,
        'errors_per_class': errors_per_class_json,
        'top_confusion_pairs': [
            {
                'true_class': class_names[pair[0]],
                'predicted_class': class_names[pair[1]],
                'count': int(pair[2])
            }
            for pair in confusion_pairs[:10]
        ]
    }
    
    json_path = os.path.join(output_dir, f'{model_name}_test_results.json')
    
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"\n💾 Complete results saved: {json_path}")
    
    print("\n" + "="*100)
    print("✅ EVALUATION COMPLETED")
    print("="*100)
    
    # Val vs Test comparison
    val_acc = metadata['best_val_acc']
    test_acc = results['accuracy'] * 100
    gap = abs(val_acc - test_acc)
    
    print(f"\n📈 Val vs Test comparison:")
    print(f"   Val Acc  : {val_acc:.2f}%")
    print(f"   Test Acc : {test_acc:.2f}%")
    print(f"   Gap      : {gap:.2f}%")
    
    if gap < 2:
        print(f"   ✅ Excellent! Gap < 2% → Very robust model")
    elif gap < 5:
        print(f"   ✅ Good! Gap < 5% → Robust model")
    elif gap < 10:
        print(f"   ⚠️  Moderate gap (5-10%) → Acceptable model but could be improved")
    else:
        print(f"   ❌ High gap (>10%) → Overfitting on val set, consider ensembling")
    
    print("\n" + "="*100)


if __name__ == "__main__":
    main()