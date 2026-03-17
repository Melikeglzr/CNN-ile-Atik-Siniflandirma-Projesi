import torch.nn as nn
from torchvision import models

def get_model(num_classes=12):
    # Önceden eğitilmiş (pretrained) ResNet50 yüklüyoruz
    model = models.resnet50(weights='DEFAULT')
    
    # Modelin son katmanını kendi sınıf sayımıza (12) göre güncelliyoruz
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.2), # Ezberlemeyi önlemek için bazı nöronları rastgele kapatır
        nn.Linear(in_features, num_classes)
    )
    
    return model