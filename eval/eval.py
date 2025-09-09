import json
import torch
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score

class Evaluator:
    def __init__(self, model_type, model_path, class_map_path="../outputs/id_to_class.json"):
        
        self.model_type = model_type
        self.model_path = model_path
        self.class_map = self._load_class_map(class_map_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize the appropriate model
        if model_type == 'efficientnetv2':
            from models.classification.efficientnetv2.model import EfficientNetV2
            self.model = EfficientNetV2(model_name=self._get_model_name_from_path(model_path), 
                                      num_classes=len(self.class_map))
        elif model_type == 'vit':
            from models.classification.vit.model import VisionTransformer
            self.model = VisionTransformer(model_name=self._get_model_name_from_path(model_path), 
                                         num_classes=len(self.class_map))
        elif model_type == 'fastervit':
            from models.classification.fastervit.model import FasterViT
            self.model = FasterViT(model_name=self._get_model_name_from_path(model_path), 
                                 num_classes=len(self.class_map))
        else:
            raise ValueError(f"Unknown model type: {model_type}. Choose from: efficientnetv2, vit, fastervit")
        
        # Load the trained model weights
        self._load_model_weights(model_path)
        self.model.to(self.device)
        self.model.eval()
    
    def _get_model_name_from_path(self, model_path):
        """Extract model name from checkpoint if available, otherwise use default"""
        # This is a placeholder - you might want to store model name in checkpoint metadata
        if 'efficientnetv2' in str(model_path):
            return 'efficientnetv2_s'
        elif 'vit' in str(model_path):
            return 'vit_base_patch16_224'
        elif 'fastervit' in str(model_path):
            return 'faster_vit_0'
        return 'default'
    
    def _load_model_weights(self, model_path):
        """Load model weights from checkpoint"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        print(f"Loaded model weights from {model_path}")
    
    def _load_class_map(self, path):
        try:
            with open(path, 'r') as f:
                class_map = json.load(f)
                # Convert string keys to integers
                return {int(k): v for k, v in class_map.items()}
        except FileNotFoundError:
            print(f"Class map file not found at {path}")
            return {i: f"class_{i}" for i in range(1000)}  # Default fallback
    
    def evaluate(self, dataloader):
        """
        Evaluate the model on the given dataloader
        
        Args:
            dataloader: PyTorch DataLoader for evaluation data
        
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        print(f"Evaluating {self.model_type.upper()} model")
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in dataloader:
                if len(batch) == 2:
                    images, labels = batch
                else:
                    images = batch[0]
                    labels = batch[1] if len(batch) > 1 else None
                
                images = images.to(self.device)
                if labels is not None:
                    labels = labels.to(self.device)
                
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                if labels is not None:
                    all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        
        metrics = {}
        
        if len(all_labels) > 0:
            all_labels = np.array(all_labels)
            
            # Basic classification metrics
            metrics['accuracy'] = float(accuracy_score(all_labels, all_preds))
            metrics['precision'] = float(precision_score(all_labels, all_preds, average='macro', zero_division=0))
            metrics['recall'] = float(recall_score(all_labels, all_preds, average='macro', zero_division=0))
            metrics['f1'] = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))

            # Confusion matrix
            metrics['confusion_matrix'] = confusion_matrix(all_labels, all_preds).tolist()
            
            # AUC metrics
            num_classes = all_probs.shape[1]
            if num_classes == 2:
                metrics['auc_roc'] = float(roc_auc_score(all_labels, all_probs[:, 1]))
                metrics['auc_pr'] = float(average_precision_score(all_labels, all_probs[:, 1]))
            else:
                try:
                    metrics['auc_roc'] = float(roc_auc_score(all_labels, all_probs, multi_class='ovr'))
                    metrics['auc_pr'] = float(average_precision_score(all_labels, all_probs))
                except:
                    metrics['auc_roc'] = 0.0
                    metrics['auc_pr'] = 0.0
            
            # Per-class metrics
            metrics['precision_per_class'] = precision_score(all_labels, all_preds, average=None, zero_division=0).tolist()
            metrics['recall_per_class'] = recall_score(all_labels, all_preds, average=None, zero_division=0).tolist()
            metrics['f1_per_class'] = f1_score(all_labels, all_preds, average=None, zero_division=0).tolist()
        
        # Always return predictions and probabilities
        metrics['predictions'] = all_preds.tolist()
        metrics['probabilities'] = all_probs.tolist()
        
        print(f"Evaluation results: { {k: v for k, v in metrics.items() if k not in ['confusion_matrix', 'predictions', 'probabilities']} }")
        return metrics
    
    def predict(self, image_tensor):

        print(f"Running prediction on image tensor of shape {image_tensor.shape}")
        
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device).unsqueeze(0)  # Add batch dimension
            outputs = self.model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            pred_class = preds.item()
            confidence = probs[0, pred_class].item()
            
            # Get top-k predictions
            topk_probs, topk_indices = torch.topk(probs, k=min(5, probs.shape[1]))
            
            results = {
                'predicted_class': pred_class,
                'predicted_class_name': self.class_map.get(pred_class, f"class_{pred_class}"),
                'confidence': confidence,
                'all_probabilities': probs.cpu().numpy().tolist()[0],
                'top_predictions': []
            }
            
            for i, (prob, idx) in enumerate(zip(topk_probs[0], topk_indices[0])):
                results['top_predictions'].append({
                    'class_index': idx.item(),
                    'class_name': self.class_map.get(idx.item(), f"class_{idx.item()}"),
                    'probability': prob.item()
                })
        
        return results
    
    def predict_batch(self, image_batch):
        
        print(f"Running batch prediction on {len(image_batch)} images")
        
        with torch.no_grad():
            image_batch = image_batch.to(self.device)
            outputs = self.model(image_batch)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            batch_results = []
            for i in range(len(image_batch)):
                pred_class = preds[i].item()
                confidence = probs[i, pred_class].item()
                
                batch_results.append({
                    'predicted_class': pred_class,
                    'predicted_class_name': self.class_map.get(pred_class, f"class_{pred_class}"),
                    'confidence': confidence
                })
        
        return batch_results

# Example usage
if __name__ == "__main__":
    
    # Initialize evaluator
    evaluator = Evaluator(
        model_type='efficientnetv2',
        model_path='../outputs/checkpoints/best_model.pth',
        class_map_path='../outputs/id_to_class.json'
    )
    
    # Evaluate on validation dataloader
    metrics = evaluator.evaluate(val_dataloader)
    
    # Make prediction on single image
    # (assuming image_tensor is already preprocessed)
    result = evaluator.predict(image_tensor)
    print(f"Prediction: {result['predicted_class_name']} with confidence {result['confidence']:.4f}")
    
    pass