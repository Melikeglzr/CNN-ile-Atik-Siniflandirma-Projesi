import torch
from PIL import Image
import matplotlib.pyplot as plt
from src.data_loader import get_data_loaders
from src.model import get_model
from torchvision import transforms

# ✅ Windows için doğru device seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def predict_image(image_path, model_path="garbage_model.pth"):
    _, _, _, class_names = get_data_loaders("data_split", batch_size=1)

    model = get_model(num_classes=len(class_names))

    # ✅ EN ÖNEMLİ SATIR: map_location
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    img_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = img_transforms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        conf, pred = torch.max(probabilities, 0)

        predicted_class = class_names[pred.item()]
        confidence_score = conf.item() * 100

    plt.imshow(image)
    plt.title(f"Tahmin: {predicted_class} (%{confidence_score:.2f} Emin)")
    plt.axis("off")
    plt.show()

    print(f"Bu bir '{predicted_class}'! (%{confidence_score:.2f} güvenle)")

if __name__ == "__main__":
    img_path = input("Test etmek istenilen resmin yolu: ")
    predict_image(img_path)