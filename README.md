# Eksperimen Klasifikasi Image: CNN, ResNet18, dan VGG11-BN

Notebook [deepL.ipynb](deepL.ipynb) membandingkan tiga arsitektur pada dataset dua kelas dan tiga jenis augmentasi. Semua model dilatih tanpa bobot pretrained. Augmentasi hanya digabungkan ke data training; validasi dan test tetap menggunakan data original.

## Konfigurasi eksperimen

- Dataset: `dataset-genimage/train` dan `dataset-genimage/test`
- Kelas: `0` dan `1`
- Pembagian: 7.514 training, 1.325 validasi, 2.161 test
- Pembagian validasi: 15% dengan seed 42
- Ukuran gambar: 128 x 128
- Batch size: 32
- Epoch: 5
- Optimizer: AdamW
- Learning rate: `1e-3`
- Loss: Cross Entropy
- Device: CPU pada hasil yang tercatat
- Variasi data: Original, Color shift, Contrast, Rotate
- Data augmentasi per variasi: 1.000 gambar
- Model: CNN kustom, ResNet18, dan VGG11-BN
- Checkpoint dipilih berdasarkan akurasi validasi terbaik

Data augmentasi tidak digunakan pada validasi atau test.

## Hasil eksperimen

### CNN + Original

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 5 |
| Akurasi validasi | 82.57% |
| Akurasi test | 82.00% |
| Precision kelas 1 | 73.09% |
| Recall kelas 1 | 78.31% |
| F1 kelas 1 | 75.61% |
| Confusion matrix | `[[1169, 222], [167, 603]]` |

### CNN + Color shift

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 4 |
| Akurasi validasi | 82.26% |
| Akurasi test | 82.69% |
| Precision kelas 1 | 82.78% |
| Recall kelas 1 | 64.94% |
| F1 kelas 1 | 72.78% |
| Confusion matrix | `[[1287, 104], [270, 500]]` |

### CNN + Contrast

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 4 |
| Akurasi validasi | 81.58% |
| Akurasi test | 80.98% |
| Precision kelas 1 | 72.30% |
| Recall kelas 1 | 75.58% |
| F1 kelas 1 | 73.90% |
| Confusion matrix | `[[1168, 223], [188, 582]]` |

### CNN + Rotate

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 4 |
| Akurasi validasi | 82.79% |
| Akurasi test | 82.65% |
| Precision kelas 1 | 78.92% |
| Recall kelas 1 | 70.00% |
| F1 kelas 1 | 74.19% |
| Confusion matrix | `[[1247, 144], [231, 539]]` |

### ResNet18 + Original

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 4 |
| Akurasi validasi | 82.64% |
| Akurasi test | 80.52% |
| Precision kelas 1 | 84.83% |
| Recall kelas 1 | 55.19% |
| F1 kelas 1 | 66.88% |
| Confusion matrix | `[[1315, 76], [345, 425]]` |

### ResNet18 + Color shift

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 3 |
| Akurasi validasi | 83.70% |
| Akurasi test | 82.32% |
| Precision kelas 1 | 80.89% |
| Recall kelas 1 | 65.97% |
| F1 kelas 1 | 72.68% |
| Confusion matrix | `[[1271, 120], [262, 508]]` |

### ResNet18 + Contrast

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 3 |
| Akurasi validasi | 82.87% |
| Akurasi test | 82.92% |
| Precision kelas 1 | 81.67% |
| Recall kelas 1 | 67.14% |
| F1 kelas 1 | 73.70% |
| Confusion matrix | `[[1275, 116], [253, 517]]` |

### ResNet18 + Rotate

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 2 |
| Akurasi validasi | 82.72% |
| Akurasi test | 81.21% |
| Precision kelas 1 | 74.53% |
| Recall kelas 1 | 71.82% |
| F1 kelas 1 | 73.15% |
| Confusion matrix | `[[1202, 189], [217, 553]]` |

### VGG11-BN + Original

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 4 |
| Akurasi validasi | 82.79% |
| Akurasi test | 82.05% |
| Precision kelas 1 | 84.98% |
| Recall kelas 1 | 60.26% |
| F1 kelas 1 | 70.52% |
| Confusion matrix | `[[1309, 82], [306, 464]]` |

### VGG11-BN + Color shift

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 4 |
| Akurasi validasi | 82.57% |
| Akurasi test | 81.95% |
| Precision kelas 1 | 81.15% |
| Recall kelas 1 | 64.29% |
| F1 kelas 1 | 71.74% |
| Confusion matrix | `[[1276, 115], [275, 495]]` |

### VGG11-BN + Contrast

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 3 |
| Akurasi validasi | 81.96% |
| Akurasi test | 81.49% |
| Precision kelas 1 | 73.18% |
| Recall kelas 1 | 75.84% |
| F1 kelas 1 | 74.49% |
| Confusion matrix | `[[1177, 214], [186, 584]]` |

### VGG11-BN + Rotate

| Metrik | Hasil |
|---|---:|
| Epoch terbaik | 5 |
| Akurasi validasi | 83.32% |
| Akurasi test | 83.94% |
| Precision kelas 1 | 84.17% |
| Recall kelas 1 | 67.66% |
| F1 kelas 1 | 75.02% |
| Confusion matrix | `[[1293, 98], [249, 521]]` |

## Ringkasan performa

- Akurasi test tertinggi: **VGG11-BN + Rotate**, 83.94%.
- F1 tertinggi: **CNN + Original**, 75.61%.
- Pada CNN, Color shift menghasilkan akurasi test tertinggi 82.69%, tetapi menurunkan recall dan F1 dibanding Original.
- Pada ResNet18, Contrast menghasilkan akurasi test tertinggi 82.92% dan meningkatkan akurasi sebesar 2.40 poin persentase dari eksperimen Original.
- Pada VGG11-BN, Rotate menghasilkan akurasi test tertinggi 83.94%, 1.89 poin persentase di atas VGG Original.
- Di antara semua variasi Original, VGG memiliki akurasi test tertinggi 82.05%, sedangkan CNN memiliki F1 tertinggi 75.61%.
- Augmentasi paling konsisten untuk ResNet18: Color shift, Contrast, dan Rotate semuanya meningkatkan akurasi test dibanding Original.

Dalam setiap confusion matrix, urutan matriks adalah `[[TN, FP], [FN, TP]]`. Jumlah test adalah 1.391 sampel kelas 0 dan 770 sampel kelas 1.

## Kesimpulan

- VGG11-BN + Rotate adalah konfigurasi dengan akurasi test tertinggi.
- CNN + Original memberikan keseimbangan recall dan precision terbaik berdasarkan F1 tertinggi.
- Contrast paling membantu recall pada CNN dan VGG; pada dua arsitektur tersebut recall Contrast lebih tinggi dari sebagian besar variasi lain.
- ResNet18 original cenderung lebih konservatif terhadap kelas 1: precision tinggi tetapi recall rendah.

## Menjalankan eksperimen

1. Siapkan folder `dataset-genimage/train`, `dataset-genimage/test`, dan `augmented/{colorshift,contrast,rotate}/images`.
2. Jalankan `deepL.ipynb` dari atas ke bawah.
3. Ubah `EPOCHS`, `BATCH_SIZE`, atau `LEARNING_RATE` pada cell setup jika diperlukan.
