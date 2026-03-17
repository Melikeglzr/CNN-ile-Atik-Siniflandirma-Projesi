import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from src.data_loader import get_data_loaders
from src.model import get_model

# Cihaz ayarı
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def evaluate_model(model_path="garbage_model.pth"):
    # Verileri yükle
    _, _, test_loader, class_names = get_data_loaders("data_split", batch_size=32)
    
    # Modeli yükle (Eğer kaydetmediysen eğitimi tekrar çalıştırıp kaydetmemiz gerekebilir aşko)
    model = get_model(num_classes=len(class_names))
    # model.load_state_dict(torch.load(model_path)) # Modelini kaydettiysen burayı aç
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # 1. Metrik Raporu (Madde 1)
    print("\n--- PERFORMANS METRİKLERİ ---")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # 2. Karmaşıklık Matrisi (Confusion Matrix)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Tahmin Edilen')
    plt.ylabel('Gerçek Değer')
    plt.title('Karmaşıklık Matrisi')
    plt.show()

if __name__ == "__main__":
    # Not: Eğer modelini eğitirken torch.save(model.state_dict(), "garbage_model.pth") 
    # komutuyla kaydetmediysen, değerlendirme yapabilmek için modeli kaydetmen lazım aşko.
    evaluate_model()