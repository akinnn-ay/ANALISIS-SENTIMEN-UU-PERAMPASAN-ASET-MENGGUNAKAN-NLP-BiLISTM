# Analisis Sentimen UU Perampasan Aset dengan BiLSTM

Proyek NLP untuk mengklasifikasikan komentar media sosial (TikTok, X, dan Instagram) tentang UU Perampasan Aset ke dalam tiga kelas sentimen:

- **setuju** — mendukung RUU/UU Perampasan Aset
- **netral** — bertanya, tidak memihak, atau arahnya tidak jelas
- **tidak setuju** — menolak, meragukan, atau menyindir

Model utama adalah **BiLSTM** (Bidirectional Long Short-Term Memory). Sebagai pembanding, notebook juga melatih baseline **TF-IDF + Logistic Regression**.

## Dataset

File: `DATASET_SENTIMEN_UU_PERAMPASAN_ASET.csv`

| Kolom | Keterangan |
|---|---|
| `text` | teks komentar |
| `label` | kelas sentimen: `setuju`, `netral`, `tidak setuju` |

Dataset berisi **4.955 komentar** dengan distribusi awal:

| Label | Jumlah |
|---|---:|
| netral | 2.294 |
| tidak setuju | 1.611 |
| setuju | 1.050 |

Kelas `netral` jauh lebih banyak daripada kelas lain, sehingga evaluasi memakai **F1-Macro** dan pelatihan memakai `class_weight='balanced'`.

## Struktur Repo

```text
.
├── SENTIMEN_UU_PERAMPASAN_ASET_BILSTM.ipynb   # notebook utama
├── DATASET_SENTIMEN_UU_PERAMPASAN_ASET.csv    # dataset
├── requirements.txt                            # dependensi Python
├── .gitignore                                  # mengabaikan file hasil pelatihan
└── README.md                                   # panduan ini
```

Setelah notebook dijalankan, akan dihasilkan:

```text
├── model_bilstm_sentimen.keras      # model BiLSTM terlatih
├── bilstm_vocab.json                # kosakata, MAX_LEN, dan nama kelas
└── hasil_prediksi_sentimen_bilstm.csv  # prediksi seluruh data + kolom subset
```

Ketiga file hasil tersebut **tidak diunggah ke GitHub** (lihat `.gitignore`) karena berukuran besar dan bisa dibuat ulang dengan menjalankan notebook.

## Prasyarat

- **Python 3.10 atau lebih baru**, dengan versi yang didukung oleh TensorFlow yang dipasang
- Jupyter Notebook / JupyterLab, atau ekstensi Jupyter di VS Code
- RAM minimal sekitar 4 GB untuk pelatihan model
- Tidak wajib GPU; pelatihan tetap bisa berjalan di CPU

## Instalasi

```bash
git clone <URL_REPOSITORY>
cd ANALISIS-SENTIMEN-UU-PERAMPASAN-ASET-MENGGUNAKAN-NLP-BiLISTM

# 1. Buat virtual environment
python -m venv .venv

# 2. Aktifkan (Linux/macOS)
source .venv/bin/activate

# 3. Aktifkan (Windows)
# .venv\Scripts\activate

# 4. Pasang dependensi
pip install --upgrade pip
pip install -r requirements.txt
```

Jika `requirements.txt` tidak dipakai, dependensi yang sama bisa dipasang manual:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow jupyter
```

## Menjalankan Notebook

```bash
jupyter notebook SENTIMEN_UU_PERAMPASAN_ASET_BILSTM.ipynb
```

Atau buka file `.ipynb` lewat VS Code dan pilih kernel dari virtual environment `.venv` yang sudah dibuat.

Setelah notebook terbuka, jalankan **Restart Kernel and Run All Cells** agar urutan eksekusi bersih dan hasilnya konsisten.

### Import data otomatis

Sel **Import Data** tidak lagi memakai path absolut milik pembuat proyek. Notebook mencari `DATASET_SENTIMEN_UU_PERAMPASAN_ASET.csv` secara berurutan di:

1. folder kerja saat notebook dijalankan,
2. folder-folder induknya,
3. subfolder satu tingkat di dalam folder kerja.

Artinya notebook tetap menemukan dataset saat dijalankan dari folder repo, dari folder induk repo, atau dari subfolder lain di dalam repo — selama file CSV tidak dipindah atau diganti namanya.

## Alur Notebook

| Bagian | Isi |
|---|---|
| Latar belakang | konteks topik dan tujuan proyek |
| Import library & data | pemuatan dataset dengan pencarian path otomatis |
| Eksplorasi data | ukuran data, distribusi kelas, panjang komentar |
| Prapemrosesan | case folding, hapus URL/mention, tokenisasi emoji, normalisasi slang dan huruf berulang |
| Split data | 80% latih / 20% uji, stratified |
| Baseline | TF-IDF + Logistic Regression |
| Tokenisasi & padding | kosakata dari data latih saja, `MAX_LEN` dari persentil 95 |
| BiLSTM | Embedding → Dropout → BiLSTM → Dense, dengan early stopping |
| Evaluasi | accuracy, precision, recall, F1-Macro, F1-Weighted, confusion matrix |
| Inferensi | prediksi komentar baru |
| Simpan output | model `.keras`, kosakata `.json`, dan CSV hasil prediksi |

## Catatan Metodologi

- **Duplikat dihapus sebelum split** untuk mencegah *data leakage* antara data latih dan data uji.
- **TF-IDF dan kosakata hanya di-*fit* pada data latih**, bukan pada seluruh dataset.
- Stopword tidak dihapus karena komentar biasanya pendek dan kata negasi seperti "tidak" atau "bukan" justru menentukan sentimen.
- Emoji dipertahankan sebagai token tersendiri karena sering membawa nada sindiran.
- Data validasi (10% dari data latih) dipakai untuk *early stopping*; data uji baru disentuh saat evaluasi akhir.
- Hasil BiLSTM dapat sedikit berbeda antar-pelatihan karena inisialisasi acak. Untuk menguji kestabilan, jalankan ulang dengan `RANDOM_STATE` berbeda (misalnya `1`, `7`, `42`) lalu bandingkan F1-Macro.

## Troubleshooting

**`ModuleNotFoundError: No module named 'pandas'` / `tensorflow`**
Virtual environment belum aktif atau kernel Jupyter masih memakai Python global. Aktifkan `.venv`, lalu pilih ulang kernel notebook ke `.venv`.

**`FileNotFoundError: Dataset 'DATASET_SENTIMEN_UU_PERAMPASAN_ASET.csv' tidak ditemukan`**
Pastikan file CSV berada di dalam repo dan namanya tidak diubah. Jalankan notebook dari dalam folder repo, atau dari folder induk yang berisi folder repo. Pesan error akan menampilkan folder kerja yang sedang dipakai.

**TensorFlow gagal terpasang**
Periksa versi Python dengan `python --version`. Gunakan versi Python yang didukung TensorFlow, lalu buat ulang virtual environment.

**Kernel mati saat pelatihan**
Kurangi `epochs` atau `batch_size`, tutup aplikasi lain, dan pastikan RAM mencukupi. Pelatihan juga bisa dijalankan di Google Colab dengan mengunggah notebook beserta file CSV-nya.

## Lisensi dan Sumber Data

Dataset komentar dikumpulkan dari platform TikTok, X, dan Instagram untuk keperluan analisis sentimen. Gunakan data dan hasil model secara bertanggung jawab, serta hormati ketentuan platform dan privasi pemilik komentar.
