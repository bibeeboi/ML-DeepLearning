# Eksperimen LoRA: ResNet18 dan VGG11-BN

Transfer learning dengan **LoRA (Low-Rank Adaptation)** + **layer freezing** pada dataset dua kelas, dengan empat kondisi data: **original**, **color shift**, **contrast**, dan **rotate** — total 8 eksperimen (2 model × 4 kondisi). Berbeda dari eksperimen from-scratch, di sini backbone memakai bobot **pretrained ImageNet** dan seluruh backbone dibekukan; hanya adapter LoRA dan layer klasifikasi akhir yang dilatih.

| Model | Notebook sumber | Checkpoint |
|---|---|---|
| ResNet18 + LoRA | `deepL_ResNet_LoRA.ipynb` (commit `8fa744d`) | `models_exported_lora/` |
| VGG11-BN + LoRA | `deepL_VGG_LoRA.ipynb` (commit `84679f3`) | `D:\project-machine learning\models_exported_lora\` |

> Kedua notebook sudah dihapus dari working tree. Konfigurasi dan metrik di bawah diambil dari versi terakhirnya di riwayat git beserta output training yang tersimpan di notebook.

## 1. Konfigurasi

### Dataset

| Split | Total |
|---|---:|
| Train (setelah split validasi) | 7.514 |
| Validasi (15%, stratified) | 1.325 |
| Test | 2.161 |

- Sumber: `dataset-genimage/train/{0,1}` dan `dataset-genimage/test/{0,1}`; kelas `0` dan `1`.
- Augmentasi: 1.000 gambar per metode di `augmented/{colorshift,contrast,rotate}/images`.
- Test memakai distribusi yang sama seperti eksperimen sebelumnya: 1.391 kelas 0 dan 770 kelas 1.

### Hyperparameter

| Parameter | Nilai |
|---|---|
| Preprocessing | `Resize(144)` → `CenterCrop(128)` → `ToTensor()` |
| Normalisasi | mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` (statistik ImageNet) |
| Ukuran input | 128 × 128 |
| Batch size | 32 |
| Epoch | 5 |
| Optimizer | AdamW (`1e-3`), hanya pada parameter trainable |
| Loss | Cross Entropy |
| Validation fraction | 0,15 (stratified, seed 42) |
| Device | CUDA (ResNet), CPU (VGG) |

Normalisasi memakai statistik ImageNet karena backbone memakai bobot pretrained, bukan `(0.5, 0.5, 0.5)` seperti pada eksperimen from-scratch.

### Konfigurasi LoRA

| Parameter | Nilai |
|---|---|
| `LORA_R` (rank) | 8 |
| `LORA_ALPHA` | 16 |
| `LORA_DROPOUT` | 0,1 |
| `HEAD_DROPOUT` | 0,4 |
| `merge_weights` | `False` (bobot LoRA tidak di-merge agar `state_dict` konsisten) |
| Library | `loralib` (dipasang otomatis bila belum ada) |

### Arsitektur dan layer freezing

| Model | Backbone | Head klasifikasi | Parameter dilatih |
|---|---|---|---|
| ResNet18 | `resnet18(weights=DEFAULT)`, dibekukan | `LoRA Linear(512→256) → ReLU → Dropout(0.4) → Linear(256→2)` | 6.658 dari 11.314.498 (**0,06%**) |
| VGG11-BN | `vgg11_bn(weights=DEFAULT)`, dibekukan | `LoRA Linear(512→256) → ReLU → Dropout(0.4) → Linear(256→2)` | 6.658 dari 9.363.970 (**0,07%**) |

Alur freezing pada `create_model()`:

1. Semua parameter di-set `requires_grad = False`.
2. Hanya `lora_A` dan `lora_B` pada modul `lora.Linear` dibuka kembali.
3. Layer klasifikasi terakhir `Linear(256→2)` dilatih penuh.

Pada VGG11-BN, `avgpool` diganti `AdaptiveAvgPool2d((1,1))` dan `classifier` diganti head di atas. Jumlah parameter trainable identik di kedua model karena hanya berasal dari head, bukan dari backbone.

## 2. Proses eksperimen

1. **Split data** — stratified 85% train / 15% validasi dengan seed 42.
2. **Persiapan kondisi data**:
   - `Original`: hanya data train original.
   - `Color shift` / `Contrast` / `Rotate`: `ConcatDataset([train_original, augmented[variant]])`, menambah 1.000 gambar ke data training.
3. **Membangun model** — load bobot pretrained ImageNet (diunduh otomatis sekali), pasang head LoRA, lalu bekukan backbone sesuai aturan di atas.
4. **Training** — 5 epoch; optimizer hanya menerima parameter `requires_grad=True`, sehingga gradien tidak pernah menyentuh backbone.
5. **Seleksi checkpoint** — bobot dengan akurasi validasi terbaik per eksperimen.
6. **Export** — checkpoint disimpan sebagai `<model>_lora_<data>.pt` berisi bobot lengkap (backbone + LoRA + head) dan `lora_config`.
7. **Evaluasi** — checkpoint terbaik diuji pada test set original yang sama untuk semua run.

Augmentasi hanya masuk ke data training; validasi dan test selalu data original.

## 3. Hasil

Nilai dalam persen. Confusion matrix berformat `[[TN, FP], [FN, TP]]`.

### ResNet18 + LoRA

| Data | Epoch terbaik | Val acc | Test acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 4 | 77,13 | 77,60 | 71,41 | 61,95 | 66,34 | `[[1200, 191], [293, 477]]` |
| Color shift | 4 | 77,21 | **77,83** | 72,35 | 61,17 | 66,29 | `[[1211, 180], [299, 471]]` |
| Contrast | 5 | 77,36 | 78,16 | 71,29 | 64,81 | **67,89** | `[[1190, 201], [271, 499]]` |
| Rotate | 5 | **78,19** | 78,11 | **73,24** | 60,78 | 66,43 | `[[1220, 171], [302, 468]]` |

### VGG11-BN + LoRA

| Data | Epoch terbaik | Val acc | Test acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 5 | 81,58 | 80,80 | 71,89 | 75,71 | 73,75 | `[[1163, 228], [187, 583]]` |
| Color shift | 4 | 81,51 | 80,98 | 72,47 | 75,19 | **73,80** | `[[1171, 220], [191, 579]]` |
| Contrast | 4 | 81,66 | **81,17** | **73,48** | 73,77 | 73,62 | `[[1186, 205], [202, 568]]` |
| Rotate | 3 | **81,96** | 80,80 | 71,89 | 75,71 | 73,75 | `[[1163, 228], [187, 583]]` |

### Perbandingan antar-kondisi

Format sel: **akurasi test / F1 kelas 1** (%).

| Model | Original | Color shift | Contrast | Rotate |
|---|---|---|---|---|
| ResNet18 + LoRA | 77,60 / 66,34 | 77,83 / 66,29 | 78,16 / **67,89** | **78,11** / 66,43 |
| VGG11-BN + LoRA | 80,80 / 73,75 | 80,98 / **73,80** | **81,17** / 73,62 | 80,80 / 73,75 |

### LoRA vs full fine-tuning

Akurasi test (%) dari eksperimen sebelumnya (`CNN.ipynb`, `ResNet.ipynb`, `VGG.ipynb`) sebagai pembanding:

| Model | Training | Original | Color shift | Contrast | Rotate |
|---|---|---:|---:|---:|---:|
| ResNet18 | full fine-tuning | 82,23 | 82,46 | 82,05 | 82,60 |
| ResNet18 | LoRA (0,06% param) | 77,60 | 77,83 | 78,16 | 78,11 |
| VGG11-BN | full fine-tuning | 82,74 | 83,34 | 83,06 | 83,16 |
| VGG11-BN | LoRA (0,07% param) | 80,80 | 80,98 | 81,17 | 80,80 |

## 4. Analisis

- **LoRA tidak mengalahkan full fine-tuning** pada akurasi: ResNet18 turun ~4,5 poin persentase, VGG11-BN turun ~2 poin. Penyebab utamanya hanya 0,06–0,07% parameter yang dilatih, sehingga kapasitas adaptasi terbatas.
- **Trade-off precision/recall berbeda antar model.** ResNet18 + LoRA justru *menurunkan* recall kelas 1 dibanding full fine-tuning (66,36→61,95 pada Original). VGG11-BN + LoRA sebaliknya: recall naik tajam (64,55→75,71) dengan precision sedikit turun (83,25→71,89), sehingga F1-nya sedikit lebih tinggi (72,71→73,75). LoRA pada VGG memberi classifier yang lebih seimbang.
- **VGG11-BN + LoRA jauh lebih stabil** daripada ResNet18 + LoRA: recall 73–76% di semua kondisi, sedangkan ResNet18 + LoRA tertahan di 60–65%.
- **Augmentasi hampir tidak berpengaruh.** Rentang akurasi test ResNet18 + LoRA hanya 77,60–78,16% dan VGG11-BN + LoRA 80,80–81,17%. Dengan adaptasi sekecil ini, variasi data tidak banyak mengubah hasil.
- **Contrast** konsisten menjadi kondisi terbaik untuk akurasi pada kedua model (78,16% ResNet, 81,17% VGG).
- **Anomali:** metrik test VGG11-BN + LoRA pada `Original` dan `Rotate` identik persis (akurasi, precision, recall, F1, dan confusion matrix), meski akurasi validasi dan epoch terbaiknya berbeda. Kemungkinan kedua checkpoint menghasilkan prediksi yang sama pada test set; perlu verifikasi ulang bila akan dipakai.
- VGG11-BN + LoRA dilatih di CPU, sedangkan ResNet18 + LoRA di CUDA.

## 5. Kesimpulan

1. LoRA dengan `r=8`, `alpha=16` dan layer freezing melatih <0,1% parameter, tapi akurasi test masih 2–4,5 poin di bawah full fine-tuning.
2. **VGG11-BN + LoRA** lebih baik daripada ResNet18 + LoRA: akurasi test lebih tinggi (80,80–81,17% vs 77,60–78,16%) dan F1 lebih tinggi (73,6–73,8% vs 66,3–67,9%).
3. LoRA paling berguna untuk menaikkan recall kelas 1 pada VGG11-BN tanpa melatih ulang backbone.
4. Augmentasi tidak memberi perbaikan berarti pada rezim parameter-efficient ini.
