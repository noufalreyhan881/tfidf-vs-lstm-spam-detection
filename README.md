# Deteksi Spam Komentar YouTube: TF-IDF vs LSTM

Proyek mata kuliah NLP, Cakrawala University.
Membandingkan baseline **TF-IDF + Logistic Regression** dengan model **LSTM** (PyTorch) untuk mengklasifikasikan komentar YouTube sebagai spam atau bukan spam, lalu menganalisis di mana kedua model masih keliru.

**Kelompok 5:**
- Noufal Rifata Reyhan
- Achmad Farrel Wardhana
- Nanda Fadila

## Dataset

- **Nama:** YouTube Spam Collection
- **Sumber:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/380/youtube%2Bspam%2Bcollection
- **DOI:** 10.24432/C58885
- **Pembuat:** T.C. Alberto dan J.V. Lochter (didonasikan ke UCI pada 25 Maret 2017)
- **Lisensi:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Bahasa:** Inggris
- **Tanggal akses:** 28 November 2026
- **Isi:** 1.956 komentar asli dari 5 video YouTube, dengan label biner (`CLASS = 1` spam, `CLASS = 0` bukan spam).

Karena lisensinya CC BY 4.0, file data disertakan di `data/raw/` dengan kredit kepada pembuat di atas.

### Data manifest

| File | Jumlah baris |
|---|---|
| `Youtube01-Psy.csv` | 350 |
| `Youtube02-KatyPerry.csv` | 350 |
| `Youtube03-LMFAO.csv` | 438 |
| `Youtube04-Eminem.csv` | 448 |
| `Youtube05-Shakira.csv` | 370 |
| **Total** | **1.956** |

Dokumentasi UCI menyebut kolom label bernama `TAG`, sedangkan pada file bernama `CLASS`. Kolom `DATE` kosong pada 245 baris (dokumentasi menyebut tidak ada nilai kosong), dan kolom ini tidak dipakai.

### Data pribadi

File data memuat kolom `AUTHOR` (nama pengguna YouTube). Kolom ini **tidak dipakai sebagai fitur**, dan contoh teks yang ditampilkan di laporan dianonimkan.

## Alur Singkat

1. **Pembersihan teks:** entitas HTML diubah ke karakter asli, karakter tak terlihat dibuang, URL diganti token `<url>`, spasi dirapikan, huruf kecil.
2. **Duplikat dibuang** (berdasarkan teks bersih): 1.956 menjadi **1.670** komentar. Alasan dan dampaknya diuji di bagian 3.2–3.6: dedup dibandingkan dengan pemberian bobot frekuensi dan dengan menyimpan duplikat di train.
3. **Split stratified 70/15/15** dengan seed 42: train **1.169**, validation **250**, test **251**. Tidak ada teks yang sama di dua split.
4. **Baseline:** TF-IDF (kata tunggal dan pasangan dua kata, minimal muncul di 2 komentar, 2.755 fitur) + Logistic Regression. TF-IDF dipelajari hanya dari train set.
5. **LSTM:** vocabulary 1.209 token dari train, panjang input 64 token, embedding 64, LSTM 1 lapisan (hidden 64), dropout 0,3, Adam (lr 0,001), batch 32, 20 epoch, bobot dipilih dari epoch dengan macro-F1 validation terbaik (epoch 11). 110.721 parameter, dilatih di CPU.
6. **Evaluasi:** accuracy, macro-F1, precision/recall/F1 per kelas, confusion matrix, serta kurva ROC dan Precision-Recall.
7. **Analisis kesalahan** pada test set, satu perbaikan sederhana yang diuji (kurva ambang keputusan), contoh perhitungan attention manual, dan demo.
8. **Cara membaca kurva:** ringkasan tiap grafik di bagian 10.

## Hasil

| Model | Macro-F1 validation | Accuracy test | Macro-F1 test | Jumlah salah (test, dari 251) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,915 | 0,936 | **0,936** | 16 |
| LSTM | 0,919 | 0,892 | 0,891 | 27 |

- Pada **test set**, baseline lebih baik daripada LSTM. Pada validation, LSTM hanya unggul 0,004 (satu komentar).
- Kesalahan terbanyak pada kedua model adalah **spam yang lolos**.
- LSTM menunjukkan tanda overfitting (loss train terus turun, loss validation tidak ikut membaik).
- Pada kurva, TF-IDF + LR juga lebih baik: AUC **0,979** vs **0,945**, dan average precision **0,977** vs **0,954**.
- Uji duplikat pada test set bersih yang sama: dedup **0,936**, dedup + bobot frekuensi **0,936**, dedup + duplikat di train **0,932**. Duplikat menambah frekuensi kemunculan, bukan informasi baru.
- Perbaikan yang diuji (menurunkan ambang keputusan baseline dari 0,50 ke 0,45) **tidak membantu** pada validation: macro-F1 tetap 0,915 dan jumlah kesalahan tetap 21.

## Batasan

- Test set kecil (251 komentar): satu komentar setara sekitar 0,4% accuracy.
- LSTM hanya satu kali training dengan satu seed dan satu konfigurasi tanpa tuning. Hasil bisa berbeda pada seed lain.
- Split acak, bukan per video, sehingga komentar dari video yang sama ada di train dan test.
- Uji pengaruh duplikat memakai baseline TF-IDF + LR saja, bukan LSTM, karena tujuannya mengisolasi efek duplikat.
- Tokenisasi sederhana membuang tanda baca dan emoji.
- Kesimpulan hanya berlaku untuk pengaturan pada proyek ini, bukan untuk LSTM atau TF-IDF secara umum.

Pembahasan lengkap, termasuk dugaan penyebab kesalahan, ada di notebook.

## Struktur Repository

```
.
├── data/
│   └── raw/                  # 5 file CSV dataset
├── notebooks/
│   └── midterm_nlp.ipynb     # seluruh pipeline: EDA, baseline, LSTM, evaluasi, error analysis, demo
├── requirements.txt
├── .gitignore
└── README.md
```

## Cara Menjalankan

**Environment yang dipakai:** Python 3.11.5. Versi library ada di `requirements.txt`:
pandas 3.0.6, numpy 1.26.4, scikit-learn 1.9.1, matplotlib 3.7.1, seaborn 0.13.2, torch 2.5.1.

```bash
git clone https://github.com/noufalreyhan881/tfidf-vs-lstm-spam-detection.git
cd tfidf-vs-lstm-spam-detection

python -m venv .venv
.venv\Scripts\activate          # Windows. Di Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pip install notebook ipykernel  # untuk menjalankan notebook di luar VS Code
```

Lalu buka `notebooks/midterm_nlp.ipynb` dan jalankan **Restart lalu Run All** dari atas. Notebook dijalankan dari folder `notebooks/` (path data memakai `../data/raw`).

- Seed: **42** (dipasang di sel setup dan diulang sebelum model LSTM dibuat).
- Perangkat: **CPU**.
- Training LSTM berjalan di CPU sehingga butuh beberapa saat.
- Hasil bisa sedikit berbeda bila versi library atau perangkat berbeda.

### Mengunduh ulang data (opsional)

Unduh zip dari halaman UCI di atas, ekstrak, lalu taruh kelima file `Youtube0X-*.csv` di `data/raw/`. Abaikan folder `__MACOSX` bila ada.

## Kredit

Dataset: T.C. Alberto dan J.V. Lochter, *YouTube Spam Collection*, UCI Machine Learning Repository, DOI 10.24432/C58885, lisensi CC BY 4.0.