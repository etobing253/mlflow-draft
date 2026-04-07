# **Dokumentasi Scalable ML**
---

## **Instalasi**
---

- Tools yang dibutuhkan untuk mengikuti course ini adalah:
  - Python
  - Jupyter Notebook
  - VS Code
  - Docker
  - SQL Editor (optional)

- Jika ingin menggunakan Virtual Environment, bisa mengikuti tutorial berikut

  ```
  python -m venv venv

  # activate venv if in WSL / Linux
  source venv/bin/activate

  # activate venv if in Powershell
  .\venv\Scripts\Activate.ps1
  ```

- Jika sudah, lakukan instalasi library yang dibutuhkan untuk sesi 2 s.d sesi 4. Masukkan command di terminal

  ```
  pip install -r requirements.txt
  ```

- Pastikan juga sudah memiliki Docker, karena langkah selanjutnya adalah menjalankan service Data Source kita.
- Tetapi sebelum itu, kita setup terlebih dahulu environment yang ada di `.env` atau bisa menggunakan as it is sesuai dengan repo

- Untuk jalankan service docker, masukkan command di terminal

  ```
  docker compose up -d
  ```

- Untuk mengecek apakah sudah up atau tidak service nya, masukkan command `docker ps`

**PASTIKAN SEMUA TOOLS DAN LIBRARY SUDAH DIINSTALL AGAR KETIKA MASUK SESI TIDAK TERJADI KENDALA!**

## **Architecture**
---

![workflow-scalable-ml](assets/workflow-scalable-ml.png)

### **Sesi 2**
---

- Pada sesi ini adalah melakukan Experiment Tracking dengan menggunakan `mlflow`
- Run MLFlow Dashboard `mlflow server --host localhost --port 8080` lalu buka `http://127.0.0.1:8080`
- Untuk eksplorasi notebook pada sesi ini ada di `explore_case.ipynb`
- Pada sesi 2 ini juga melakukan convert Notebook menjadi Python Script agar bisa digunakan pada sesi selanjutnya
- Untuk script, dimasukkan ke dalam folder `src/`

### **Sesi 3**
---

- Pada sesi ini adalah melakukan simulasi serve model agar bisa digunakan oleh end-users
- Goals dari sesi ini adalah bisa melakukan prediksi menggunakan API dengan skema **Batch Predict** dan **Online Predict**
- Untuk script API ada di `api.py` dan untuk menjalankan API bisa masukkan command `fastapi dev api.py`
- Buka link `http://127.0.0.1:8000/docs`

- Untuk melakukan online predict, bisa coba menggunakan data di bawah ini

```json
{
  "city": "Seattle",
  "bedrooms": 2,
  "bathrooms": 3,
  "sqft_living": 3650,
  "sqft_lot": 9050,
  "sqft_above": 2000,
  "sqft_basement": "1340",
  "floors": 2,
  "waterfront": false,
  "view": 3,
  "condition": 4,
  "yr_built": 1990,
  "yr_renovated": "2002"
}
```

- Untuk melakukan batch predict bisa menggunakan file `batch_predict.csv`

### **Sesi 4**
---

- Pada sesi 4 ini adalah melakukan simulasi Monitoring dan Retraining Model dengan menggunakan Streamlit sebagai Interface
- Goals dari sesi ini adalah mengambil informasi yang ada di Dashboard MLFlow lalu kita tampilkan di Streamlit
- Selain itu, untuk melakukan Retraining Model kita juga store information terbaru ke dalam MLFlow 
- Pada sesi ini matikan terlebih dahulu API dengan di terminal masukkan command `CTRL + C`
- Lalu jalankan Streamlit di terminal dengan command `streamlit run app.py`