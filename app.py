import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.data_loader import get_data_loaders
from src.model import get_model

# ✅ cihaz seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model_and_classes(model_path="garbage_model.pth"):
    _, _, _, class_names = get_data_loaders("data_split", batch_size=1)

    model = get_model(num_classes=len(class_names))
    state_dict = torch.load(model_path, map_location=device)  # 🔥 kritik
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, class_names

def preprocess(pil_img: Image.Image):
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return tfm(pil_img).unsqueeze(0).to(device)

def predict_topk(pil_img, model, class_names, topk=3):
    x = preprocess(pil_img)
    with torch.no_grad():
        logits = model(x)[0]
        probs = torch.softmax(logits, dim=0)

    top_probs, top_idxs = torch.topk(probs, k=min(topk, len(class_names)))
    results = [(class_names[i.item()], float(p.item()) * 100)
               for p, i in zip(top_probs, top_idxs)]

    # bar chart için tüm olasılıklar
    all_probs = {class_names[i]: float(probs[i].item()) for i in range(len(class_names))}
    return results, all_probs

# ---------------- UI ----------------
st.set_page_config(page_title="Garbage Classification", page_icon="🗑️", layout="centered")

st.title("🗑️ Çöp Sınıflandırma Arayüzü")
st.write("Bir çöp fotoğrafı yükle → model sınıfını tahmin etsin.")

model_path = st.text_input("Model dosyası", "garbage_model.pth")

model, class_names = load_model_and_classes(model_path=model_path)

uploaded = st.file_uploader("Fotoğraf yükle (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Yüklenen Fotoğraf", use_container_width=True)

    if st.button("Tahmin Et 🔍"):
        with st.spinner("Model tahmin yapıyor..."):
            results, all_probs = predict_topk(img, model, class_names, topk=3)

        best_cls, best_conf = results[0]
        st.success(f"✅ Tahmin: **{best_cls}** — **%{best_conf:.2f}**")

        st.subheader("🏆 Top-3 Tahmin")
        for rank, (cls, conf) in enumerate(results, start=1):
            medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else "🥉")
            st.write(f"{medal} **{cls}** — %{conf:.2f}")

        st.subheader("📊 Tüm Sınıf Olasılıkları")
        st.bar_chart(all_probs)

st.caption(f"Çalışan cihaz: {device}")
