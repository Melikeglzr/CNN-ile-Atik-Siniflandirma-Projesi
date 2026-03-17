import torch
import torch.nn as nn
import torch.optim as optim
import time
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score
from src.data_loader import get_data_loaders
from src.model import get_model

# --- 1. CIHAZ KONTROLÜ ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Model şu an burada çalışıyor: {device}")

# --- 2. HIPERPARAMETRELER ---
EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 32
DATA_DIR = "data_split"

# --- 3. VERİ VE MODEL HAZIRLIĞI ---
train_loader, val_loader, test_loader, class_names = get_data_loaders(DATA_DIR, BATCH_SIZE)
model = get_model(num_classes=len(class_names)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. METRİKLERİ TUTMA ---
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []
f1_scores = []

best_acc = 0.0  # en iyi doğruluk için

def train_model():
    global best_acc
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        # Eğitim kaybı ve doğruluk
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # Validation kaybı, doğruluk ve F1-score
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())

        val_loss /= len(val_loader)
        val_acc = 100 * correct_val / total_val
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # F1-score (weighted)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        f1_scores.append(f1)

        print(f"Epoch [{epoch+1}/{EPOCHS}] - "
              f"Train Loss: {train_loss:.4f}, Train Acc: %{train_acc:.2f} - "
              f"Val Loss: {val_loss:.4f}, Val Acc: %{val_acc:.2f} - F1: {f1:.4f}")

        # En iyi modeli kaydet
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "garbage_model.pth")
            print(f"Model kaydedildi! (Val Acc: %{best_acc:.2f})")

    end_time = time.time()
    print(f"Eğitim bitti, Toplam süre: {end_time - start_time:.2f} saniye")

    # --- 5. GRAFİKLER ---
    epochs_range = range(1, EPOCHS+1)

    plt.figure(figsize=(12,5))
    plt.plot(epochs_range, train_losses, label='Train Loss')
    plt.plot(epochs_range, val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train vs Validation Loss')
    plt.legend()
    plt.show()

    plt.figure(figsize=(12,5))
    plt.plot(epochs_range, train_accuracies, label='Train Accuracy')
    plt.plot(epochs_range, val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Train vs Validation Accuracy')
    plt.legend()
    plt.show()

    # --- 6. HYPERPARAM TABLOSU ---
    hyperparam_results = pd.DataFrame({
        "Batch Size": [BATCH_SIZE],
        "Learning Rate": [LEARNING_RATE],
        "Epochs": [EPOCHS],
        "Train Acc (%)": [train_accuracies[-1]],
        "Val Acc (%)": [val_accuracies[-1]],
        "F1-Weighted": [f1_scores[-1]]
    })

    print("\n--- Hiperparametre Sonuçları ---")
    print(hyperparam_results)
    hyperparam_results.to_csv("hyperparameter_results.csv", index=False)
    print("CSV kaydedildi: hyperparameter_results.csv")

if __name__ == "__main__":
    print(6666)
    train_model()