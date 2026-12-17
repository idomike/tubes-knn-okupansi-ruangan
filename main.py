import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("output", exist_ok=True)

def siapkan_dataset():
    df_train_full = pd.read_csv("dataset/datatraining.txt")
    df_test = pd.read_csv("dataset/datatest2.txt")

    split_idx = int(0.8 * len(df_train_full))
    df_train = df_train_full.iloc[:split_idx]
    df_val = df_train_full.iloc[split_idx:]

    return df_train, df_val, df_test

def main():
    df_train, df_val, df_test = siapkan_dataset()

    fitur = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio']
    target = 'Occupancy'

    X_train, y_train = df_train[fitur], df_train[target]
    X_val, y_val = df_val[fitur], df_val[target]
    X_test, y_test = df_test[fitur], df_test[target]

    print(f"Data Training (80% awal) : {len(X_train)} baris")
    print(f"Data Validasi (20% akhir): {len(X_val)} baris")
    print(f"Data Uji (datatest2.txt) : {len(X_test)} baris\n")

    knn_raw = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
    knn_raw.fit(X_train, y_train)
    acc_raw = accuracy_score(y_test, knn_raw.predict(X_test))
    print(f"[HASIL 1] Akurasi KNN (K=5) TANPA Normalisasi (datatest2.txt): {acc_raw * 100:.2f}%")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    daftar_k = [1, 3, 5, 7, 9, 11, 13, 15]
    akurasi_val = []

    print("\n--- Tuning Nilai K Menggunakan Data Validasi (20% akhir) ---")
    for k in daftar_k:
        model = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        model.fit(X_train_scaled, y_train)
        acc = accuracy_score(y_val, model.predict(X_val_scaled))
        akurasi_val.append(acc)
        print(f"K = {k:2d} -> Akurasi Validasi: {acc * 100:.2f}%")

    best_idx = int(np.argmax(akurasi_val))
    best_k = daftar_k[best_idx]
    print(f"\n[PILIHAN K] K Terbaik dari Validasi: K = {best_k} (Akurasi Val: {akurasi_val[best_idx] * 100:.2f}%)")

    final_knn = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')
    final_knn.fit(X_train_scaled, y_train)
    y_pred_test = final_knn.predict(X_test_scaled)
    acc_test = accuracy_score(y_test, y_pred_test)

    print(f"\n[HASIL 2] Akurasi Final datatest2.txt (K = {best_k}, StandardScaler): {acc_test * 100:.2f}%")
    print("\n--- Classification Report Data Uji (datatest2.txt) ---")
    print(classification_report(y_test, y_pred_test, target_names=['Kosong (0)', 'Terisi (1)']))

    plt.figure(figsize=(8, 5))
    plt.plot(daftar_k, [a * 100 for a in akurasi_val], marker='o', linestyle='-', color='#1f77b4', linewidth=2)
    plt.title('Tuning Nilai K pada Data Validasi (Setelah Normalisasi)', fontsize=13, fontweight='bold')
    plt.xlabel('Nilai K (Jumlah Tetangga Terdekat)', fontsize=11)
    plt.ylabel('Akurasi Validasi (%)', fontsize=11)
    plt.xticks(daftar_k)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("output/grafik_tuning_k.png", dpi=300)
    plt.close()

    cm = confusion_matrix(y_test, y_pred_test)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Prediksi Kosong (0)', 'Prediksi Terisi (1)'],
                yticklabels=['Aktual Kosong (0)', 'Aktual Terisi (1)'])
    plt.title(f'Confusion Matrix datatest2.txt (K = {best_k})', fontsize=13, fontweight='bold')
    plt.ylabel('Kelas Aktual', fontsize=11)
    plt.xlabel('Kelas Prediksi', fontsize=11)
    plt.tight_layout()
    plt.savefig("output/confusion_matrix.png", dpi=300)
    plt.close()

    print("[INFO] Grafik terbaru berhasil disimpan di folder 'output/'.")

if __name__ == "__main__":
    main()