# Eksperimen Baseline Klasik: Histogram Warna, LBP, dan HOG

Baseline *machine learning klasik* untuk klasifikasi image dua kelas, memakai tiga metode ekstraksi fitur (**Histogram Warna**, **Local Binary Patterns (LBP)**, **Histogram of Oriented Gradients (HOG)**) dengan classifier **SVM linear**. Notebook: [`Klasik_baseline_augmented_LBP.ipynb`](Klasik_baseline_augmented_LBP.ipynb).

Total 12 eksperimen: 3 fitur × 4 kondisi data (baseline/original, color shift, contrast, rotate). Berbeda dari eksperimen deep learning, di sini tidak ada training epoch — SVM dilatih sekali (`fit`), dan augmentasi ditambahkan ke data training dengan cara menumpuk vektor fitur.

## 1. Konfigurasi

### Dataset

| Split | Kelas 0 | Kelas 1 | Total |
|---|---:|---:|---:|
| Train | 5.609 | 3.230 | 8.839 |
| Test | 1.391 | 770 | 2.161 |

- Sumber: `dataset-genimage/train/{0,1}` dan `dataset-genimage/test/{0,1}`.
- Augmentasi: 1.000 gambar per skenario di `augmented/{colorshift,contrast,rotate}/images`.
- **Tidak ada validation split.** Model dilatih pada seluruh data train dan langsung dievaluasi pada test set, sehingga tidak ada pemilihan checkpoint maupun tuning hyperparameter.

### Preprocessing

Untuk setiap gambar, sebelum ekstraksi fitur:

1. **Resize** ke 256 × 256 (RGB).
2. **Center crop** ke 224 × 224.
3. **Grayscale** (hanya untuk fitur LBP dan HOG; Histogram Warna tetap memakai RGB).

Tahap **min-max rescale ke `[0, 1]`** didemokan di bagian eksplorasi notebook, tetapi fungsi ekstraksi fitur yang dipakai di eksperimen menghitung fitur langsung pada citra `uint8` (0–255). Jadi rescale tidak ikut diterapkan pada hasil di bawah.

### Ekstraksi fitur

| Fitur | Parameter | Dimensi vektor |
|---|---|---:|
| Histogram Warna | 256 bin per channel R/G/B, dinormalisasi (`cv2.normalize`) | 768 |
| LBP | `radius=1`, `n_points=8`, `method='uniform'`; histogram 10 bin (`n_points+2`) dinormalisasi | 10 |
| HOG | `orientations=8`, `pixels_per_cell=(16,16)`, `cells_per_block=(1,1)` | 1.568 |

LBP hanya menghasilkan **10 fitur**, jauh lebih sedikit dari dua metode lain — ini berpengaruh besar pada hasil (lihat bagian analisis).

### Classifier

| Parameter | Nilai |
|---|---|
| Model | `sklearn.svm.SVC` |
| Kernel | `linear` |
| `random_state` | 42 |
| Hyperparameter lain | default (`C=1.0`) |
| Feature scaling | tidak ada |
| Class weight | tidak ada |
| Pemilihan model | tidak ada (satu kali `fit`, tanpa CV) |

## 2. Proses eksperimen

1. **Ekstraksi fitur per split** (`load_data_for_feature`) — seluruh gambar train dan test dibaca, di-preprocess, lalu diubah menjadi vektor fitur. Hasil di-cache dengan `lru_cache` per fungsi ekstraktor agar tidak dihitung ulang antar-eksperimen.
2. **Baseline** — SVM dilatih pada fitur train original, dievaluasi pada test original. Dilakukan untuk ketiga fitur.
3. **Eksperimen augmentasi** (3 skenario × 3 fitur) — fitur augmentasi diambil dari `load_augmented_features`, lalu **ditumpuk** ke fitur train:
   ```
   X_train_combined = np.vstack((X_train_orig, X_aug))
   y_train_combined = np.concatenate((y_train_orig, y_aug))
   ```
   Model baru dilatih dari nol untuk setiap skenario; evaluasi tetap pada **test original yang sama**.
4. **Evaluasi** — `classification_report` dan confusion matrix, dilaporkan khusus kelas 1 (kelas minoritas).
5. **Export** — 12 model disimpan sebagai `.joblib` ke `exported_models/`.

Karena augmentasi hanya menambah data training dan test tidak berubah, perbandingan antar-skenario bersifat apples-to-apples.

## 3. Hasil

Nilai dalam persen. Confusion matrix berformat `[[TN, FP], [FN, TP]]`, diambil langsung dari plot confusion matrix di notebook dan konsisten dengan `classification_report`.

### Ringkasan akurasi test dan F1 kelas 1

| Fitur | Baseline acc / F1 | Color shift acc / F1 | Contrast acc / F1 | Rotate acc / F1 |
|---|---|---|---|---|
| Histogram Warna | 74,22 / **49,50** | 73,85 / 48,50 | 73,90 / 48,82 | 74,18 / 49,36 |
| LBP | 64,37 / 0,00 | 64,37 / 0,00 | 64,37 / 0,00 | 64,37 / 0,00 |
| HOG | 67,75 / 51,76 | 67,61 / 51,52 | 67,61 / **50,77** | 67,42 / 49,71 |

### Detail per fitur

**Histogram Warna**

| Kondisi | Acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Baseline | 74,22 | 81,98 | 35,45 | 49,50 | `[[1331, 60], [497, 273]]` |
| Color shift | 73,85 | 81,35 | 34,55 | 48,50 | `[[1330, 61], [504, 266]]` |
| Contrast | 73,90 | 81,02 | 34,94 | 48,82 | `[[1328, 63], [501, 269]]` |
| Rotate | 74,18 | 81,93 | 35,32 | 49,36 | `[[1331, 60], [498, 272]]` |

**LBP**

| Kondisi | Acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Baseline | 64,37 | 0,00 | 0,00 | 0,00 | `[[1391, 0], [770, 0]]` |
| Color shift | 64,37 | 0,00 | 0,00 | 0,00 | `[[1391, 0], [770, 0]]` |
| Contrast | 64,37 | 0,00 | 0,00 | 0,00 | `[[1391, 0], [770, 0]]` |
| Rotate | 64,37 | 0,00 | 0,00 | 0,00 | `[[1391, 0], [770, 0]]` |

**HOG**

| Kondisi | Acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Baseline | 67,75 | 55,41 | 48,57 | 51,76 | `[[1090, 301], [396, 374]]` |
| Color shift | 67,61 | 55,19 | 48,31 | 51,52 | `[[1089, 302], [398, 372]]` |
| Contrast | 67,61 | 55,37 | 46,88 | 50,77 | `[[1100, 291], [409, 361]]` |
| Rotate | 67,42 | 55,24 | 45,19 | 49,71 | `[[1109, 282], [422, 348]]` |

## 4. Analisis

- **LBP gagal total.** Model memprediksi kelas 0 untuk *semua* sampel (FP = 0, TP = 0), sehingga precision/recall/F1 kelas 1 = 0 dan akurasinya 64,37% — persis sama dengan akurasi baseline mayoritas (1.391/2.161). Penyebab paling masuk akal: LBP hanya menyediakan **10 fitur** teragregasi per gambar, sehingga SVM linear tidak punya cukup informasi untuk memisahkan kelas. Akibatnya LBP tidak berguna sebagai baseline pada setup ini.
- **Histogram Warna memberi akurasi tertinggi (74,22%)** tetapi dengan trade-off ekstrem: precision kelas 1 81,98% sementara recall hanya 35,45%. Model sangat konservatif — ketika menebak kelas 1 biasanya benar, tapi 64,5% sampel kelas 1 terlewat. Ini pola yang sama dengan model deep learning pada dataset ini.
- **HOG paling seimbang** antara precision (55,41%) dan recall (48,57%), tetapi akurasinya paling rendah (67,75%). F1-nya (51,76%) sedikit di atas Histogram Warna.
- **Augmentasi tidak membantu sama sekali.** Pada ketiga fitur, setiap skenario augmentasi menghasilkan skor yang sama atau sedikit lebih buruk dari baseline:
  - Histogram Warna: 74,22 → 73,85 / 73,90 / 74,18.
  - HOG: F1 turun konsisten 51,76 → 51,52 / 50,77 / 49,71.
  - Perbedaannya sangat tipis (≤0,7 poin), menunjukkan tambahan 1.000 gambar augmentasi tidak menambah informasi yang bisa dieksploitasi fitur-fitur ini.
- **Perbandingan dengan deep learning:** baseline klasik terbaik (74,22%) masih ~8 poin persentase di bawah CNN/ResNet18/VGG11-BN from-scratch (~82–83%), dan jauh di bawah saat deep learning memakai augmentasi.

## 5. Kesimpulan

1. **Histogram Warna** adalah fitur klasik terbaik untuk akurasi (74,22%), **HOG** untuk keseimbangan precision/recall (F1 51,76%).
2. **LBP dengan 10 bin tidak layak** dipakai sendirian; perlu konfigurasi berbeda (grid LBP, `P`/`radius` lebih besar, atau penggabungan fitur) atau classifier non-linear.
3. **Augmentasi colorshift/contrast/rotate tidak memberi manfaat** pada rezim fitur tangan ini — hasil hampir identik dengan baseline.
4. Semua model klasik masih di bawah baseline deep learning, sehingga deep learning lebih tepat sebagai pendekatan utama untuk dataset ini.

## 6. Menjalankan eksperimen

1. Sesuaikan path dataset di notebook — nilainya di-hardcode:
   - dataset: `D:\project-machine learning\dataset-genimage`
   - augmentasi: `D:\project-machine learning\augmented`
2. Jalankan notebook dari atas ke bawah. Cell eksplorasi (resize, crop, rescale, visualisasi fitur) hanya untuk demonstrasi dan boleh dilewati.
3. Setiap eksperimen melatih SVM baru dari nol; cell terakhir mengekspor 12 model ke `exported_models/*.joblib`.

**Catatan:** notebook tidak menyertakan validation split, hyperparameter tuning, atau feature scaling. Semua hasil di README ini berasal dari output yang tersimpan di notebook itu sendiri.
