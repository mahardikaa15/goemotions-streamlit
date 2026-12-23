# GoEmotions Streamlit App

Aplikasi web untuk mendeteksi emosi pada komentar berbahasa Inggris
(klasifikasi emosi multi-label, 28 kelas) menggunakan EmoBERTa-base
yang di-fine-tune pada dataset GoEmotions.

- **Demo aplikasi:** https://goemotions-app-muxtspzdausg3hg27kbhhp.streamlit.app/
- **Model:** https://huggingface.co/melatimahardika/goemotions-emoberta-base

## Fitur
- Input komentar bebas atau 4 contoh siap pakai
- Emosi terdeteksi berdasarkan ambang keputusan (threshold) yang bisa diatur
- Grafik probabilitas per emosi
- Skor kelompok Ekman (7 kelas) dan sentimen (4 kelas)

## Model
EmoBERTa-base di-fine-tune untuk klasifikasi emosi multi-label pada
GoEmotions (28 label). Bobot model disimpan di Hugging Face dan diunduh
otomatis oleh aplikasi. Threshold bawaan dibaca dari `meta.json`
(dipilih dari data dev).

## Menjalankan secara lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
- `app.py` — aplikasi Streamlit
- `requirements.txt` — daftar paket

## Dataset dan sitasi
GoEmotions (Demszky et al., 2020), dirilis oleh Google Research dengan
lisensi Apache 2.0.
Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S.
(2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL 2020.

## Penulis
Melati Mahardika — Informatika, Universitas Muhammadiyah Malang
