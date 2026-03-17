import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_data_loaders
from model import get_model
import time

# --- 1. CIHAZ KONTROLÜ ---
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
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

def train_model():
    start_time = time.time()
    best_acc = 0.0 # En iyi doğruluğu takip etmek için
    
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
            
        train_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss/len(train_loader):.4f} - Acc: %{train_acc:.2f}")


        if train_acc > best_acc:
            best_acc = train_acc
            torch.save(model.state_dict(), "garbage_model.pth")
            print(f"Model kaydedildi (Acc: %{best_acc:.2f})")

    end_time = time.time()
    print(f"Eğitim bitti, Toplam süre: {end_time - start_time:.2f} saniye")

if __name__ == "__main__":
    train_model()