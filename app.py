import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Oda Doluluk Tahmini", layout="wide")

@st.cache_resource
def yukle():
    return joblib.load("model.joblib")

@st.cache_data
def veri():
    return pd.read_csv("data/Occupancy_Estimation.csv")

paket, df = yukle(), veri()
model, sutunlar = paket["model"], paket["sutunlar"]

st.title("Oda doluluk tahmini")
st.write(f"Sensör değerlerinden odadaki kişi sayısını (0-3) tahmin eder. Model: {paket['ad']}")
tek, toplu = st.tabs(["Tek ölçüm", "CSV ile toplu tahmin"])

with tek:
    secim = st.selectbox("Örnek ölçümle doldur (verideki gerçek sınıf)", [0, 1, 2, 3])
    # her sınıftan ortadaki kayıt örnek olarak alınır
    grup = df[df.Room_Occupancy_Count == secim]
    ornek = grup.iloc[len(grup) // 2]
    degerler, kolon = {}, st.columns(4)
    for i, s in enumerate(sutunlar):
        degerler[s] = kolon[i % 4].number_input(s, value=float(ornek[s]), format="%.3f", key=f"{s}_{secim}")
    if st.button("Tahmin et", type="primary"):
        st.metric("Tahmini kişi sayısı", int(model.predict(pd.DataFrame([degerler]))[0]))

with toplu:
    dosya = st.file_uploader("Sensör sütunlarını içeren CSV", type="csv")
    if dosya:
        yeni = pd.read_csv(dosya)
        eksik = [s for s in sutunlar if s not in yeni.columns]
        if eksik:
            st.error("Eksik sütunlar: " + ", ".join(eksik))
        else:
            yeni["Tahmin"] = model.predict(yeni[sutunlar])
            st.dataframe(yeni)
            st.download_button("Sonuçları indir", yeni.to_csv(index=False), "tahminler.csv")
