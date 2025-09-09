import os
import math
import shutil
import json
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import datasets
from collections import Counter
import timm
from torchmetrics import Precision, Recall, Accuracy, F1Score
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
import os


print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")


class Trainer:
    def __init__(self, config):
        self.cfg = config
        os.makedirs(self.cfg["save_dir"], exist_ok=True)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this server.")
        self.device = torch.device("cuda")

        print("Mixed Precision Training: Disabled (removed for simplicity)")

        # Datasets and loaders
        self.filter_classes()
        self.train_data, self.val_data = self.get_datasets()
        self.train_loader, self.val_loader = self.get_dataloaders()

        # Model
        self.model = self.build_model(self.cfg, self.device, self.train_data)

        # Optimizer
        optimizer_type = self.cfg.get("optimizer_type", "AdamW")
        if optimizer_type == "AdamW":
            self.opt = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.cfg["base_lr"],
                weight_decay=self.cfg["weight_decay"]
            )
        elif optimizer_type == "Adam":
            self.opt = torch.optim.Adam(
                self.model.parameters(),
                lr=self.cfg["base_lr"],
                weight_decay=self.cfg["weight_decay"]
            )
        elif optimizer_type == "SGD":
            self.opt = torch.optim.SGD(
                self.model.parameters(),
                lr=self.cfg["base_lr"],
                weight_decay=self.cfg["weight_decay"],
                momentum=self.cfg.get("momentum", 0.9)
            )
        print(f"Using {optimizer_type} optimizer")

        # Loss function
        loss_type = self.cfg.get("loss_type", "CrossEntropyLoss")
        if loss_type == "CrossEntropyLoss":
            self.criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg["label_smoothing"])
        elif loss_type == "NLLLoss":
            self.criterion = nn.NLLLoss()
        elif loss_type == "MSELoss":
            self.criterion = nn.MSELoss()
        print(f"Using {loss_type} loss function")

        # Scheduler
        self.total_steps = self.cfg["epochs"] * len(self.train_loader)
        self.warmup_steps = self.cfg["warmup_epochs"] * len(self.train_loader)

        # Metrics
        self.precision = Precision(task='multiclass', num_classes=len(self.train_data.classes), average='macro').to(self.device)
        self.recall = Recall(task='multiclass', num_classes=len(self.train_data.classes), average='macro').to(self.device)
        self.accuracy = Accuracy(task='multiclass', num_classes=len(self.train_data.classes)).to(self.device)
        self.f1 = F1Score(task='multiclass', num_classes=len(self.train_data.classes), average='macro').to(self.device)

        self.best_acc = 0.0
        self.global_step = 0

        # Save class names to JSON
        self.save_class_names()

    def get_datasets(self):
        # Define transforms
        train_transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        train_data = datasets.ImageFolder(self.cfg["train_path"], transform=train_transform)
        val_data = datasets.ImageFolder(self.cfg["val_path"], transform=val_transform)
        
        return train_data, val_data

    def build_model(self, cfg, device, train_data):
        model_name = cfg.get("vit_model", "vit_base_patch16_224")
        pretrained = cfg.get("pretrained", True)
        num_classes = cfg.get("num_classes", len(train_data.classes))

        available_models = timm.list_models("vit*")

        if model_name not in available_models:
            raise ValueError(
                f"Model '{model_name}' not found. Available ViTs are: {available_models}"
            )

        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        ).to(device)

        return model

    # Dataset filtering
    def filter_classes(self):
        print(f"Checking dataset for classes with < {self.cfg['min_samples_per_class']} images...")
        train_data_tmp = datasets.ImageFolder(self.cfg["train_path"], transform=T.ToTensor())
        class_counts = Counter([label for _, label in train_data_tmp.samples])
        idx_to_class = {v: k for k, v in train_data_tmp.class_to_idx.items()}

        to_remove = [idx_to_class[idx] for idx, count in class_counts.items()
                            if count < self.cfg["min_samples_per_class"]]
        print(f"Found {len(to_remove)} classes to remove: {to_remove}")

        for split_path in [self.cfg["train_path"], self.cfg["val_path"]]:
            for cls in to_remove:
                cls_path = os.path.join(split_path, cls)
                if os.path.exists(cls_path):
                    shutil.rmtree(cls_path)
                    print(f"Removed {cls_path}")
        print("Dataset filtering complete!")

    # Dataloaders
    def get_dataloaders(self):
        train_loader = DataLoader(
            self.train_data,
            batch_size=self.cfg["batch_size"],
            shuffle=True,
            drop_last=True,
            num_workers=self.cfg["num_workers"],
            pin_memory=True,
            persistent_workers=True
        )
        val_loader = DataLoader(
            self.val_data,
            batch_size=self.cfg["batch_size"],
            shuffle=False,
            num_workers=self.cfg["num_workers"],
            pin_memory=True,
            persistent_workers=True
        )
        return train_loader, val_loader

    # Learning rate schedule
    def lr_schedule(self, step):
        if step < self.warmup_steps:
            return (step + 1) / max(1, self.warmup_steps)
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return (self.cfg["min_lr"] / self.cfg["base_lr"]) + \
               (1 - (self.cfg["min_lr"] / self.cfg["base_lr"])) * cosine

    # Backbone freezing
    def set_backbone_trainable(self, trainable: bool):
        for name, p in self.model.named_parameters():
            if "head" in name or "fc" in name or "classifier" in name:
                p.requires_grad = True
            else:
                p.requires_grad = trainable

    # Save class names
    def save_class_names(self):
        class_names = self.train_data.classes
        save_path = os.path.join(self.cfg["save_dir"], "class_names.json")
        with open(save_path, "w") as f:
            json.dump(class_names, f, indent=4)
        print(f"Class names saved to {save_path}")

    # Training loop
    def train(self):
        print(f"Training for {self.cfg['epochs']} epochs…")
        self.set_backbone_trainable(False)

        for epoch in range(1, self.cfg["epochs"] + 1):
            self.model.train()
            running_loss, running_correct, running_total = 0.0, 0, 0

            if epoch == self.cfg["warmup_epochs"] + 1:
                self.set_backbone_trainable(True)

            for images, targets in tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.cfg['epochs']}", leave=False):
                images, targets = images.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)

                lr = self.cfg["base_lr"] * self.lr_schedule(self.global_step)
                for pg in self.opt.param_groups:
                    pg["lr"] = lr

                self.opt.zero_grad(set_to_none=True)
                
                # Simple forward pass without mixed precision
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                loss.backward()
                self.opt.step()

                running_loss += loss.item()
                preds = outputs.argmax(dim=1)
                running_correct += preds.eq(targets).sum().item()
                running_total += targets.size(0)

                self.global_step += 1

            train_loss = running_loss / len(self.train_loader)
            train_acc = running_correct / running_total

            val_loss, val_acc, precision, recall, f1 = self.validate()

            print(
                f"Epoch {epoch:>3}/{self.cfg['epochs']} | "
                f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
                f"val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f} | "
                f"P: {precision:.4f} | R: {recall:.4f} | F1: {f1:.4f}"
            )

            if val_acc > self.best_acc:
                self.best_acc = val_acc
                torch.save(self.model.state_dict(), os.path.join(self.cfg["save_dir"], "best_model.pth"))
                print(f"Best so far: acc={self.best_acc:.4f} (epoch {epoch})")

        torch.save(self.model.state_dict(), os.path.join(self.cfg["save_dir"], "model_final.pth"))
        print("Training finished.")

    # Validation loop
    def validate(self):
        self.model.eval()
        self.precision.reset(); self.recall.reset(); self.accuracy.reset(); self.f1.reset()
        val_loss, running_correct, running_total = 0.0, 0, 0

        with torch.no_grad():
            for images, targets in self.val_loader:
                images, targets = images.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                
                # Simple forward pass without mixed precision
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                val_loss += loss.item()

                preds = outputs.argmax(dim=1)
                running_correct += preds.eq(targets).sum().item()
                running_total += targets.size(0)

                self.precision.update(preds, targets)
                self.recall.update(preds, targets)
                self.accuracy.update(preds, targets)
                self.f1.update(preds, targets)

        val_loss /= len(self.val_loader)
        val_acc = running_correct / running_total
        return val_loss, val_acc, self.precision.compute(), self.recall.compute(), self.f1.compute()

    # Inference on one batch
    def inference_one_batch(self):
        print("\nRunning inference on one batch of validation images...")
        inference_loader = DataLoader(
            self.val_data,
            batch_size=self.cfg["inference_batch_size"],
            shuffle=False,
            num_workers=self.cfg["num_workers"],
            pin_memory=True
        )

        self.model.eval()
        results = {}
        with torch.no_grad():
            for i, (images, _) in enumerate(inference_loader):
                images = images.to(self.device, non_blocking=True)
                
                # Simple forward pass without mixed precision
                outputs = self.model(images)
                
                probs = torch.softmax(outputs, dim=1)
                confs, preds = probs.max(dim=1)

                for j in range(images.size(0)):
                    img_path, _ = inference_loader.dataset.samples[i * self.cfg["inference_batch_size"] + j]
                    img_name = os.path.basename(img_path)
                    pred_class = inference_loader.dataset.classes[preds[j].item()]
                    confidence = confs[j].item()
                    results[img_name] = {"name": pred_class, "confidence": round(confidence, 4)}

                break  # only one batch

        for k, v in results.items():
            print(f"{k}: {v}")


def main():
    config = {
        "dataset_path": "/opt/dev/datasets/data_crops",
        "train_path": "/opt/dev/datasets/data_crops/train",
        "val_path": "/opt/dev/datasets/data_crops/val",
        "save_dir": "/opt/dev/models/save/vit",

        # Model configuration
        "vit_model": "vit_base_patch16_224",  # Change to any ViT model from timm

        # Training configuration
        "epochs": 2,
        "warmup_epochs": 3,
        "batch_size": 128,
        "inference_batch_size": 16,
        "base_lr": 5e-4,
        "min_lr": 1e-6,
        "weight_decay": 0.05,
        "label_smoothing": 0.1,
        "num_workers": 6,
        "min_samples_per_class": 900,

        # Optimizer and Loss
        "optimizer_type": "AdamW",           # AdamW, Adam, SGD
        "loss_type": "CrossEntropyLoss",     # CrossEntropyLoss, NLLLoss, MSELoss
        "momentum": 0.9                      # For SGD optimizer
    }

    trainer = Trainer(config)
    trainer.train()
    trainer.inference_one_batch()


if __name__ == "__main__":
    main()