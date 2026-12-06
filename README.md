# Eksperimen Klasifikasi Image: CNN, ResNet18, dan VGG11-BN

Perbandingan tiga arsitektur klasifikasi image pada dataset dua kelas dengan empat kondisi data: **original**, **color shift**, **contrast**, dan **rotate** — total 12 eksperimen (3 model × 4 kondisi). Semua model dilatih **from scratch** (`weights=None`), tanpa bobot pretrained.

| Model | Notebook |
|---|---|
| CNN kustom | [CNN.ipynb](CNN.ipynb) |
| ResNet18 | [ResNet.ipynb](ResNet.ipynb) |
| VGG11-BN | [VGG.ipynb](VGG.ipynb) |

## 1. Konfigurasi

### Dataset

| Split | Kelas 0 | Kelas 1 | Total |
|---|---:|---:|---:|
| Train (penuh) | 5.609 | 3.230 | 8.839 |
| Train (setelah split validasi) | — | — | 7.514 |
| Validasi (15%, stratified) | — | — | 1.325 |
| Test | 1.391 | 770 | 2.161 |

- Sumber: `dataset-genimage/train/{0,1}` dan `dataset-genimage/test/{0,1}`.
- Augmentasi: 1.000 gambar per metode pada `augmented/{colorshift,contrast,rotate}/images`, terdaftar di `augmented/metadata.csv`.
- Dataset tidak seimbang (±64% kelas 0), sehingga precision/recall/F1 dilaporkan khusus **kelas 1**.

### Hyperparameter

| Parameter | Nilai |
|---|---|
| Preprocessing | `Resize(144)` → `CenterCrop(128)` → `ToTensor()` |
| Normalisasi | mean dan std `(0.5, 0.5, 0.5)` |
| Ukuran input | 128 × 128 |
| Batch size | 32 |
| Epoch | 5 |
| Optimizer | AdamW |
| Learning rate | `1e-3` |
| Loss | Cross Entropy |
| Validation fraction | 0,15 (stratified, seed 42) |
| Pemilihan model | checkpoint dengan akurasi validasi terbaik |
| Device | CUDA, fallback ke CPU |

### Arsitektur

| Model | Detail |
|---|---|
| CNN kustom | 3 blok `Conv 3×3 → BatchNorm → ReLU → MaxPool` (3→32→64→128), `AdaptiveAvgPool(1×1)`, `Linear(128→2)` |
| ResNet18 | `torchvision.models.resnet18(weights=None)`, `fc` diganti `Linear(512→2)` |
| VGG11-BN | `torchvision.models.vgg11_bn(weights=None)`, `avgpool` diganti `AdaptiveAvgPool2d((1,1))`, classifier `Linear(512→256) → ReLU → Dropout(0.4) → Linear(256→2)` |

## 2. Proses eksperimen

1. **Split data** — data train dibagi stratified 85% train / 15% validasi dengan seed 42, sehingga proporsi kelas 0 dan 1 terjaga di kedua bagian.
2. **Persiapan kondisi data** — untuk setiap kondisi:
   - `Original`: hanya data train original.
   - `Color shift` / `Contrast` / `Rotate`: `ConcatDataset([train_original, augmented[variant]])`, jadi 1.000 gambar augmentasi ditambahkan ke data training.
3. **Training** — 5 epoch, AdamW `1e-3`, batch 32, Cross Entropy. Seed di-reset per eksperimen agar setiap run dimulai dari kondisi identik.
4. **Seleksi checkpoint** — setiap epoch dihitung akurasi validasi; bobot dengan akurasi validasi terbaik disimpan.
5. **Evaluasi** — checkpoint terbaik diuji pada **test set original yang sama** untuk semua 12 run, sehingga perbandingan antar-kondisi adil.
6. **Metrik** — accuracy, precision/recall/F1 kelas 1, dan confusion matrix.

Catatan penting: augmentasi **hanya** masuk ke data training. Validasi dan test selalu memakai data original, sehingga augmentasi tidak bisa "membocorkan" data uji.

## 3. Hasil

Nilai dalam persen. Confusion matrix berformat `[[TN, FP], [FN, TP]]`.

### CNN

| Data | Epoch terbaik | Val acc | Test acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 5 | 83,09 | 82,18 | 73,56 | 78,05 | **75,74** | `[[1175, 216], [169, 601]]` |
| Color shift | 4 | 81,96 | 82,00 | 83,72 | 61,43 | 70,86 | `[[1299, 92], [297, 473]]` |
| Contrast | 4 | 81,89 | 82,00 | 77,10 | 70,39 | 73,59 | `[[1230, 161], [228, 542]]` |
| Rotate | 4 | 82,72 | **82,65** | 77,24 | 72,73 | 74,92 | `[[1226, 165], [210, 560]]` |

### ResNet18

| Data | Epoch terbaik | Val acc | Test acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 2 | 82,19 | 82,23 | 80,35 | 66,36 | 72,69 | `[[1266, 125], [259, 511]]` |
| Color shift | 3 | **84,15** | 82,46 | 81,18 | 66,10 | 72,87 | `[[1273, 118], [261, 509]]` |
| Contrast | 5 | 82,64 | 82,05 | 80,61 | 65,32 | 72,17 | `[[1270, 121], [267, 503]]` |
| Rotate | 4 | 81,74 | **82,60** | 75,45 | **75,84** | **75,65** | `[[1201, 190], [186, 584]]` |

### VGG11-BN

| Data | Epoch terbaik | Val acc | Test acc | Precision (1) | Recall (1) | F1 (1) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 4 | 83,40 | 82,74 | 83,25 | 64,55 | 72,71 | `[[1291, 100], [273, 497]]` |
| Color shift | 5 | 83,92 | **83,34** | 82,33 | 67,79 | 74,36 | `[[1279, 112], [248, 522]]` |
| Contrast | 5 | 83,25 | 83,06 | **84,71** | 64,03 | 72,93 | `[[1302, 89], [277, 493]]` |
| Rotate | 4 | **84,00** | 83,16 | 77,07 | 75,06 | **76,05** | `[[1219, 172], [192, 578]]` |

### Perbandingan antar-model

Format sel: **akurasi test / F1 kelas 1** (%).

| Model | Original | Color shift | Contrast | Rotate |
|---|---|---|---|---|
| CNN | 82,18 / 75,74 | 82,00 / 70,86 | 82,00 / 73,59 | 82,65 / 74,92 |
| ResNet18 | 82,23 / 72,69 | 82,46 / 72,87 | 82,05 / 72,17 | 82,60 / 75,65 |
| VGG11-BN | 82,74 / 72,71 | **83,34** / 74,36 | 83,06 / 72,93 | 83,16 / **76,05** |

## 4. Analisis

- **Akurasi test tertinggi**: VGG11-BN + Color shift, **83,34%**.
- **F1 kelas 1 tertinggi**: VGG11-BN + Rotate, **76,05%**.
- Rentang akurasi seluruh run sempit (82,00–83,34%), jadi perbedaan antararsitektur kecil; hasil lebih sensitif terhadap pemilihan checkpoint dan augmentasi.
- Semua model bias ke kelas 0 (mayoritas). Pada kondisi original, recall kelas 1 hanya 64–78% meski precision cukup tinggi — model cenderung melewatkan sampel kelas 1.
- **Rotate** paling membantu ResNet18 dan VGG11-BN: recall kelas 1 naik 66,36→75,84 (ResNet) dan 64,55→75,06 (VGG), dan F1 keduanya tertinggi pada kondisi ini. Pada CNN, rotate menaikkan akurasi (82,18→82,65) tetapi recall turun (78,05→72,73).
- **Color shift** menaikkan akurasi ResNet18 (82,23→82,46) dan VGG11-BN (82,74→83,34), serta precision pada CNN (73,56→83,72) dan ResNet (80,35→81,18). Namun recall kelas 1 tidak ikut naik — model jadi lebih konservatif menebak kelas 1.
- **CNN + Original** punya recall kelas 1 tertinggi (78,05%) tetapi precision terendah (73,56%). Kombinasi precision/recall paling seimbang ada pada **ResNet18 + Rotate** (75,45 / 75,84) dan **VGG11-BN + Rotate** (77,07 / 75,06).
- Akurasi validasi ResNet18 berfluktuasi tajam antar-epoch (contoh Contrast: 72,38 → 70,94 → 82,57 → 79,17 → 82,64), tanda training belum stabil dalam 5 epoch.

## 5. Kesimpulan

1. **VGG11-BN** paling baik secara keseluruhan: akurasi test dan F1 tertinggi.
2. **Rotate** paling efektif menyeimbangkan precision dan recall kelas 1 pada ResNet18 dan VGG11-BN.
3. **Color shift** baik untuk akurasi dan precision, tetapi kurang membantu recall kelas 1.
4. Dengan 5 epoch, semua model masih di kisaran 82–83%. Peningkatan lanjutan kemungkinan butuh epoch lebih banyak, LR schedule, atau penanganan class imbalance.

## 6. Menjalankan eksperimen

Struktur folder yang dibutuhkan:

```
dataset-genimage/train/{0,1}
dataset-genimage/test/{0,1}
augmented/{colorshift,contrast,rotate}/images/{0,1}
```

1. Sesuaikan path di cell **setup** tiap notebook:
   - `CNN.ipynb` dan `VGG.ipynb`: `ROOT` di-hardcode, dan augmentasi dibaca dari `ROOT/augmented` — letakkan `augmented/` di dalam folder dataset.
   - `ResNet.ipynb`: `ROOT = Path.cwd()` bila repo punya `dataset-genimage`; augmentasi dibaca dari `ROOT/augmented` di root repo.
2. Jalankan notebook dari atas ke bawah. Setiap cell eksperimen diikuti cell export yang menyimpan checkpoint ke `cnn_models/`, `resnet_models/`, atau `vgg_models/`.
3. Untuk menyesuaikan durasi dan memori, ubah `EPOCHS`, `BATCH_SIZE`, atau `LEARNING_RATE` di cell setup.

Metrik pada README ini diambil dari output training langsung (cell summary) pada run terbaru. Cell `recovered_results` hanya fallback untuk menampilkan classification report tanpa melatih ulang, dan angkanya bisa berbeda dari run terbaru.
