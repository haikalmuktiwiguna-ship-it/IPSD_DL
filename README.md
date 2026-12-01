# Klasifikasi Citra Lesi Kulit Mpox (MSLD v2.0) dengan CNN dan ConvNeXt-Tiny

Proyek deep learning (PyTorch) untuk mengklasifikasikan citra lesi kulit ke dalam **6 kelas** pada dataset **MSLD v2.0 (Mpox Skin Lesion Dataset)**: `Chickenpox`, `Cowpox`, `HFMD`, `Healthy`, `Measles`, dan `Monkeypox`. Tiga model dibandingkan dengan skema yang sama (CLAHE + 5-fold cross validation):

| Model | Arsitektur | Input | Parameter |
|---|---|---|---|
| `model_1` | SimpleCNN (sama persis dengan arsitektur materi) | 100 × 100 | 50.876 |
| `model_2` | ModifiedCNN (modifikasi dari SimpleCNN) | 128 × 128 | 4.288.902 |
| `model_3` | ConvNeXt-Tiny pretrained ImageNet, di-*fine-tune* | 224 × 224 | 27.824.742 |

> Dataset dan file bobot model (`*.pth`) **tidak diunggah** ke repositori ini karena berukuran besar. Yang diunggah hanya source code, gambar hasil training/testing, dan file metrik.

---

## Daftar Isi
1. [Struktur Repositori](#struktur-repositori)
2. [Dataset dan Pra-pemrosesan](#dataset-dan-pra-pemrosesan)
3. [Arsitektur Model](#arsitektur-model)
4. [Konfigurasi Training](#konfigurasi-training)
5. [Hasil Training](#hasil-training)
6. [Hasil Testing](#hasil-testing)
7. [Analisis](#analisis)
8. [Cara Menjalankan](#cara-menjalankan)

---

## Struktur Repositori

```
IPSD_DL/
├── Models/
│   ├── models_1.py        # SimpleCNN (arsitektur materi)
│   ├── models_2.py        # ModifiedCNN
│   └── models_3.py        # ConvNeXt-Tiny (pretrained, fine-tuning)
├── Utils/
│   └── Getdata.py         # pembaca dataset, CLAHE, DataLoader
├── Results/
│   ├── clahe_example.png  # contoh hasil pra-pemrosesan CLAHE
│   ├── comparison.csv     # perbandingan metrik ketiga model (rata-rata 5 fold)
│   ├── model_1/ model_2/ model_3/
│   │   ├── fold1 ... fold5/   # history.csv, training_curve.png,
│   │   │                      # confusion_matrix.png, roc_curve.png, test_metrics.txt
│   │   ├── summary_folds.csv  # metrik per fold + rata-rata dan simpangan baku
│   │   └── confusion_matrix_all_folds.png
├── train.py               # script training
├── test.py                # script testing dan evaluasi
└── requirements.txt
```

## Dataset dan Pra-pemrosesan

- **Dataset:** MSLD v2.0, 6 kelas. Dataset sudah dibagi dalam **5 fold**; setiap fold memiliki folder `Train`, `Valid`, dan `Test`. Setiap fold menguji sekitar 73 gambar (total 364 gambar uji pada gabungan 5 fold).
- **Skema data:**
  - *Training* = `Train` original + `Train` augmented
  - *Validasi* = `Valid` original
  - *Testing* = `Test` original
- **Pra-pemrosesan:**
  1. **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) pada kanal L di ruang warna LAB (`clipLimit=2.0`, `tileGridSize=8×8`) untuk memperjelas kontras lesi tanpa mengubah warna asli kulit.
  2. *Resize* sesuai ukuran input tiap model (100, 128, atau 224 piksel).
  3. Normalisasi piksel ke rentang 0–1. Model 3 juga memakai normalisasi ImageNet (mean/std) di dalam model.

Contoh hasil CLAHE:

![Contoh CLAHE](Results/clahe_example.png)

## Arsitektur Model

### Model 1 – SimpleCNN (arsitektur materi)
`Conv(3→20, 5×5) → ReLU → MaxPool(3×3) → Conv(20→50, 5×5) → ReLU → MaxPool(3×3) → Linear(50·9·9 → 6) → LogSoftmax`

Satu-satunya perbedaan dari materi adalah jumlah kelas keluaran (6 kelas).

### Model 2 – ModifiedCNN
Modifikasi dari Model 1:

| Bagian | Model 1 | Model 2 |
|---|---|---|
| Input | 100×100 | 128×128 |
| Aktivasi | ReLU | LeakyReLU(0,1) |
| Kernel | 5×5, tanpa padding | 3×3, padding 1 |
| Blok konvolusi | 2 blok (20, 50 filter) | 3 blok (32, 64, 128 filter) |
| Normalisasi | – | BatchNorm di tiap blok |
| Pooling | MaxPool 3×3 | MaxPool 2×2 |
| Classifier | Linear langsung | Linear(128) → LeakyReLU → Dropout(0,5) → Linear(6) |

### Model 3 – ConvNeXt-Tiny (transfer learning)
Backbone **ConvNeXt-Tiny** berbobot **ImageNet (IMAGENET1K_V1)**. Layer klasifikasi terakhir (1000 kelas) diganti menjadi `Dropout(0,3) → Linear(768 → 6)`, lalu seluruh jaringan di-*fine-tune* dengan learning rate kecil (1e-4). Keluaran memakai LogSoftmax seperti model lain.

## Konfigurasi Training

| Pengaturan | Nilai |
|---|---|
| Framework | PyTorch |
| Loss | `NLLLoss` (pasangan dari keluaran `LogSoftmax`) |
| Optimizer | Adam, weight decay 1e-4 |
| Learning rate | 1e-3 (model 1 dan 2), 1e-4 (model 3) |
| Scheduler | `ReduceLROnPlateau` (faktor 0,5, patience 3) pada val loss |
| Early stopping | patience 7 epoch pada val accuracy |
| Batch size | 32 |
| Seed | 42 |
| Evaluasi | 5-fold cross validation; bobot terbaik (val accuracy tertinggi) dipakai untuk testing |

Jumlah epoch yang berjalan sebelum *early stopping*: model 1 sekitar 8–16 epoch, model 2 sekitar 18–26 epoch, model 3 sekitar 4–10 epoch.

## Hasil Training

Kurva loss dan accuracy (training vs validasi) untuk **fold 1**. Kurva fold lain tersedia di `Results/model_X/foldN/training_curve.png`.

**Model 1 – SimpleCNN**

![Training Model 1](Results/model_1/fold1/training_curve.png)

**Model 2 – ModifiedCNN**

![Training Model 2](Results/model_2/fold1/training_curve.png)

**Model 3 – ConvNeXt-Tiny**

![Training Model 3](Results/model_3/fold1/training_curve.png)

## Hasil Testing

### Perbandingan metrik (rata-rata ± simpangan baku, 5 fold)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro) | Waktu inferensi (ms/gambar) |
|---|---|---|---|---|---|---|
| model_1 (SimpleCNN) | 0,4770 ± 0,0713 | 0,4542 ± 0,1552 | 0,3727 ± 0,0818 | 0,3709 ± 0,1085 | 0,7520 ± 0,0440 | 0,85 |
| model_2 (ModifiedCNN) | 0,5102 ± 0,0546 | 0,4463 ± 0,1005 | 0,4306 ± 0,0665 | 0,4194 ± 0,0683 | 0,7789 ± 0,0318 | 2,49 |
| **model_3 (ConvNeXt-Tiny)** | **0,8427 ± 0,0383** | **0,8658 ± 0,0447** | **0,8129 ± 0,0454** | **0,8263 ± 0,0413** | **0,9744 ± 0,0071** | 31,27 |

### Accuracy per fold

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| model_1 | 0,5135 | 0,4146 | 0,5469 | 0,3704 | 0,5397 |
| model_2 | 0,5135 | 0,4634 | 0,6094 | 0,4568 | 0,5079 |
| model_3 | 0,7838 | 0,8415 | 0,8438 | 0,8395 | 0,9048 |

### Confusion matrix (gabungan 5 fold)

| Model 1 | Model 2 | Model 3 |
|---|---|---|
| ![CM Model 1](Results/model_1/confusion_matrix_all_folds.png) | ![CM Model 2](Results/model_2/confusion_matrix_all_folds.png) | ![CM Model 3](Results/model_3/confusion_matrix_all_folds.png) |

### Kurva ROC (fold 1)

| Model 1 | Model 2 | Model 3 |
|---|---|---|
| ![ROC Model 1](Results/model_1/fold1/roc_curve.png) | ![ROC Model 2](Results/model_2/fold1/roc_curve.png) | ![ROC Model 3](Results/model_3/fold1/roc_curve.png) |

## Analisis

1. **ConvNeXt-Tiny jauh lebih unggul.** Accuracy rata-rata 84,27% dibanding 47,70% (SimpleCNN) dan 51,02% (ModifiedCNN). ROC-AUC macro 0,974 menunjukkan model ini memisahkan kelas dengan sangat baik. Keunggulan ini berasal dari *transfer learning*: bobot ImageNet sudah mengenali tekstur dan pola visual sehingga model hanya perlu menyesuaikan diri dengan data lesi kulit yang jumlahnya terbatas.
2. **Model 1 dan 2 mengalami overfitting.** Akurasi training mencapai sekitar 92–99%, sedangkan akurasi validasi hanya sekitar 45–59%. Kedua model dilatih dari nol pada dataset yang relatif kecil, sehingga cenderung menghafal data latih.
3. **Modifikasi pada model 2 membantu, tetapi terbatas.** Penambahan blok konvolusi, BatchNorm, dan Dropout menaikkan accuracy rata-rata sekitar 3,3 poin persentase dan ROC-AUC dari 0,752 menjadi 0,779, namun belum cukup mengatasi keterbatasan data.
4. **Kelas yang sulit.** Pada confusion matrix model 3, kesalahan terbesar terjadi antara `Chickenpox` dan `Monkeypox` (17 gambar Chickenpox diprediksi Monkeypox, dan 10 gambar Monkeypox diprediksi Chickenpox); keduanya memang memiliki tampilan lesi yang mirip. Recall `Chickenpox` hanya sekitar 50%, sedangkan `HFMD` (≈98%), `Healthy` (90%), dan `Monkeypox` (≈87%) tinggi. Kelas `Measles` memiliki jumlah data paling sedikit, dan pada model 1 dan 2 sering gagal terdeteksi (F1 = 0 untuk Measles pada fold 2, 4, dan 5 di model 1, serta fold 2 di model 2).
5. **Trade-off kecepatan.** ConvNeXt-Tiny membutuhkan sekitar 31 ms per gambar, jauh lebih lambat dari model 1 (0,85 ms) dan model 2 (2,5 ms), tetapi selisih akurasinya cukup besar sehingga tetap menjadi pilihan terbaik.
6. **Stabilitas.** Simpangan baku antar fold paling kecil pada model 3 (accuracy ± 0,038; ROC-AUC ± 0,007), artinya hasilnya konsisten pada pembagian data yang berbeda.

## Cara Menjalankan

**1. Instalasi**

```bash
git clone https://github.com/haikalmuktiwiguna-ship-it/IPSD_DL.git
cd IPSD_DL
pip install -r requirements.txt
pip install torchvision   # dibutuhkan model 3 (ConvNeXt-Tiny)
```

**2. Siapkan dataset**

Unduh dataset MSLD v2.0, lalu letakkan di folder `archive/` pada root proyek (folder ini diabaikan oleh Git). Struktur yang dibaca berisi `Original Images` dan `Augmented Images`, masing-masing dengan folder `Fold1`–`Fold5` dan subfolder `Train`, `Valid`, `Test`.

**3. Training**

```bash
# satu fold
python train.py --model 1 --fold 1
# seluruh fold (5-fold cross validation)
python train.py --model 3 --all-folds
```

Opsi yang tersedia: `--epochs`, `--batch-size`, `--lr`, `--patience`, `--weighted-loss`, `--original-only`, `--no-clahe`, `--seed`, dan `--data` (lokasi dataset).

**4. Testing dan evaluasi**

```bash
python test.py --model 3 --fold 1       # satu fold
python test.py --compare --all-folds    # bandingkan semua model pada 5 fold
```

Hasil (metrik, confusion matrix, kurva ROC, dan `comparison.csv`) disimpan di folder `Results/`.

> File bobot hasil training disimpan di `Models/*.pth` dan tidak diunggah ke GitHub.
