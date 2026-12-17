# Klasifikasi Okupansi Ruangan Menggunakan Algoritma KNN

Proyek Tugas Besar mata kuliah Kecerdasan Buatan / Pembelajaran Mesin.

## Anggota Kelompok
1. Mahfud Rozaki Rahman (101032580013)
2. Ridho Ramadani Saputra (101032580019)
3. Rayhan Rhadisya Indirja (101032580025)

## Ringkasan Hasil Eksperimen
- **Data Training (80% awal `datatraining.txt`):** 6.514 baris
- **Data Validasi (20% akhir `datatraining.txt`):** 1.629 baris
- **Data Uji (`datatest2.txt`):** 9.752 baris
- **Akurasi KNN (K=5) Tanpa Normalisasi:** 96.20%
- **Nilai K Optimal (Validasi + StandardScaler):** K = 15 (Akurasi Val: 91.77%)
- **Akurasi Final Data Uji (`datatest2.txt`):** 89.98% (F1-Score Macro: 0.86)

## Cara Menjalankan Program
1. Clone repository:
```bash
git clone [https://github.com/idomike/tubes-knn-okupansi-ruangan.git](https://github.com/idomike/tubes-knn-okupansi-ruangan.git)
cd tubes-knn-okupansi-ruangan