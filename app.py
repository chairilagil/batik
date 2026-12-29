import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title='Klasifikasi Motif Batik', page_icon='🎨', layout='centered')

DESKRIPSI = {
    'kawung': 'Motif empat bulatan lonjong menyerupai buah aren yang tersusun simetris.',
    'megamendung': 'Motif awan bergaris lengkung berlapis, khas Cirebon.',
    'parang': 'Motif garis miring diagonal menyerupai huruf S yang berkesinambungan.',
}


@st.cache_resource
def muat_model():
    model = keras.models.load_model('model_batik.keras')
    with open('info_model.json') as f:
        info = json.load(f)
    return model, info


model, info = muat_model()
KELAS, IMG_SIZE = info['kelas'], tuple(info['img_size'])

st.title('🎨 Klasifikasi Motif Batik')
st.caption(f"Model CNN · {len(KELAS)} kelas: {', '.join(KELAS)} · akurasi data uji {info['akurasi_uji']:.1%}")

file = st.file_uploader('Unggah gambar batik', type=['jpg', 'jpeg', 'png'])
if file is None:
    st.info('Silakan unggah gambar batik untuk diklasifikasikan.')
    st.stop()

gambar = Image.open(file).convert('RGB')
kiri, kanan = st.columns([1, 1])
kiri.image(gambar, caption=f'Gambar asli ({gambar.size[0]}×{gambar.size[1]} px)', use_container_width=True)

input_model = np.expand_dims(np.array(gambar.resize(IMG_SIZE), dtype='float32'), 0)   # resize -> (1, H, W, 3)
peluang = model.predict(input_model, verbose=0)[0]
hasil = pd.DataFrame({'Kelas': KELAS, 'Peluang': peluang}).sort_values('Peluang', ascending=False)
kelas_pred, yakin = hasil.iloc[0]['Kelas'], hasil.iloc[0]['Peluang']

with kanan:
    st.subheader('Hasil Prediksi')
    st.metric('Motif', kelas_pred.capitalize(), f'keyakinan {yakin:.1%}')
    st.write(DESKRIPSI.get(kelas_pred, ''))
    if yakin < 0.6:
        st.warning('Keyakinan model rendah. Gambar mungkin bukan salah satu motif yang dikenali atau kurang jelas.')

st.subheader('Peluang Setiap Kelas')
st.bar_chart(hasil.set_index('Kelas'))
st.dataframe(hasil.style.format({'Peluang': '{:.2%}'}), hide_index=True, use_container_width=True)
