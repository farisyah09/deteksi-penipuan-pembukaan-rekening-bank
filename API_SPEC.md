# API Specification — Case A: Bank Account Opening Fraud Detection

Dokumen ini mendefinisikan spesifikasi REST API untuk **Case A (Deteksi Penipuan Pembukaan Rekening Bank)** berdasarkan instruksi pada `MLops 3.pdf` dan model terlatih `models/fraud_model.joblib` (`HistGradientBoostingClassifier`).

## 1. Informasi Umum

| Item | Nilai |
| --- | --- |
| Service Name | Fraud Detection API (Case A) |
| Framework | FastAPI + Uvicorn |
| Model Artifact | `models/fraud_model.joblib` (`scikit-learn` Pipeline) |
| Model Metadata | `models/fraud_model_meta.json` |
| Model Name | `fraud-hgb` |
| OpenAPI / Swagger UI | `GET /docs` |
| ReDoc UI | `GET /redoc` |
| OpenAPI JSON | `GET /openapi.json` |

## 2. Autentikasi (`x-api-key`)

Semua endpoint inferensi (`/predict`) dilindungi menggunakan **static API key** pada HTTP request header:

- **Header**: `x-api-key`
- **Lokasi**: HTTP Header (`APIKeyHeader(name="x-api-key")`)
- **Konfigurasi Server**: Environment variable `API_KEY`
- **Respon jika tidak ada / salah**: `401 Unauthorized`

```json
{
  "detail": "Invalid or missing API key"
}
```

> Di Swagger UI (`/docs`), klik tombol **Authorize** dan masukkan nilai `x-api-key` sebelum mencoba endpoint `POST /predict`.

## 3. Daftar Endpoint

### 3.1 `GET /health`

Endpoint publik (tanpa `x-api-key`) untuk memeriksa kesiapan service dan status model.

**Response `200 OK`:**
```json
{
  "status": "ok",
  "model_name": "fraud-hgb",
  "model_version": "39a31894a7ab",
  "model_loaded": true,
  "features_count": 29,
  "threshold": 0.05355479279979993
}
```

### 3.2 `POST /predict`

Melakukan inferensi skor risiko penipuan (`fraud_score`) untuk satu pengajuan pembukaan rekening berdasarkan **29 fitur** (sesuai `models/fraud_model_meta.json`).

**Headers:**
- `Content-Type: application/json`
- `x-api-key: <API_KEY>` (wajib)

**Request Body Schema (29 Fitur — Mandatory vs Optional):**

Sesuai datasheet BAF (*Bank Account Fraud*) dan `kasus_A_fraud_baf.ipynb`, terdapat **23 fitur wajib (mandatory)** dan **6 fitur opsional (optional)** yang secara alami dapat bernilai hilang (`null` / `-1`, atau `< 0` pada `intended_balcon_amount`). Nilai `-1` (dan nilai negatif pada `intended_balcon_amount`) otomatis dikonversi menjadi `NaN` sebelum masuk ke pipeline `HistGradientBoostingClassifier`.

| No | Nama Fitur | Tipe | Wajib? | Keterangan / Aturan Missing |
| --- | --- | --- | --- | --- |
| 1 | `income` | `float` | Ya | Pendapatan tahunan ternormalisasi (`0.0`–`1.0`) |
| 2 | `name_email_similarity` | `float` | Ya | Kemiripan nama dan email (`0.0`–`1.0`) |
| 3 | `prev_address_months_count` | `float \| null` | Tidak | Lama tinggal alamat sebelumnya (bulan); `null` atau `-1` = missing |
| 4 | `current_address_months_count` | `float \| null` | Tidak | Lama tinggal alamat saat ini (bulan); `null` atau `-1` = missing |
| 5 | `customer_age` | `int` | Ya | Kelompok usia pelamar (misal `10, 20, ..., 90`) |
| 6 | `days_since_request` | `float` | Ya | Jumlah hari sejak pengajuan dibuat |
| 7 | `intended_balcon_amount` | `float \| null` | Tidak | Nominal transfer saldo awal; `null` atau `< 0` = missing |
| 8 | `payment_type` | `string` | Ya | Tipe pembayaran kredit (misal `"AA"`, `"AB"`, `"AC"`, `"AD"`, `"AE"`) |
| 9 | `zip_count_4w` | `int` | Ya | Jumlah pengajuan pada kode pos sama dalam 4 minggu |
| 10 | `velocity_6h` | `float` | Ya | Rata-rata pengajuan per jam dalam 6 jam terakhir |
| 11 | `velocity_24h` | `float` | Ya | Rata-rata pengajuan per jam dalam 24 jam terakhir |
| 12 | `velocity_4w` | `float` | Ya | Rata-rata pengajuan per jam dalam 4 minggu terakhir |
| 13 | `bank_branch_count_8w` | `int` | Ya | Jumlah pengajuan di cabang bank sama dalam 8 minggu |
| 14 | `date_of_birth_distinct_emails_4w` | `int` | Ya | Jumlah email unik untuk tanggal lahir sama dalam 4 minggu |
| 15 | `employment_status` | `string` | Ya | Status pekerjaan pelamar (misal `"CA"`, `"CB"`, `"CC"`, dll.) |
| 16 | `credit_risk_score` | `int` | Ya | Skor risiko kredit internal |
| 17 | `email_is_free` | `int` | Ya | `1` jika email gratis, `0` jika domain berbayar/korporat |
| 18 | `housing_status` | `string` | Ya | Status tempat tinggal pelamar (misal `"BA"`, `"BB"`, `"BC"`, dll.) |
| 19 | `phone_home_valid` | `int` | Ya | Validitas telepon rumah (`0` / `1`) |
| 20 | `phone_mobile_valid` | `int` | Ya | Validitas telepon seluler (`0` / `1`) |
| 21 | `bank_months_count` | `float \| null` | Tidak | Lama memiliki rekening bank sebelumnya (bulan); `null` atau `-1` = missing |
| 22 | `has_other_cards` | `int` | Ya | Kepemilikan kartu lain di bank yang sama (`0` / `1`) |
| 23 | `proposed_credit_limit` | `float` | Ya | Limit kredit yang diajukan |
| 24 | `foreign_request` | `int` | Ya | Pengajuan dari luar negeri (`0` / `1`) |
| 25 | `source` | `string` | Ya | Kanal pengajuan (`"INTERNET"` atau `"TELEAPP"`) |
| 26 | `session_length_in_minutes` | `float \| null` | Tidak | Durasi sesi web/app (menit); `null` atau `-1` = missing |
| 27 | `device_os` | `string` | Ya | OS perangkat (`"linux"`, `"windows"`, `"macintosh"`, `"x11"`, `"other"`) |
| 28 | `keep_alive_session` | `int` | Ya | Opsi keep-alive sesi (`0` / `1`) |
| 29 | `device_distinct_emails_8w` | `float \| null` | Tidak | Jumlah email unik dari perangkat sama dalam 8 minggu; `null` atau `-1` = missing |

**Contoh Request Body:**
```json
{
  "income": 0.3,
  "name_email_similarity": 0.986506310633034,
  "prev_address_months_count": null,
  "current_address_months_count": 25,
  "customer_age": 40,
  "days_since_request": 0.0067353870811739,
  "intended_balcon_amount": 102.45371092469456,
  "payment_type": "AA",
  "zip_count_4w": 1059,
  "velocity_6h": 13096.035018400826,
  "velocity_24h": 7850.955007124755,
  "velocity_4w": 6742.080561007601,
  "bank_branch_count_8w": 5,
  "date_of_birth_distinct_emails_4w": 5,
  "employment_status": "CB",
  "credit_risk_score": 163,
  "email_is_free": 1,
  "housing_status": "BC",
  "phone_home_valid": 0,
  "phone_mobile_valid": 1,
  "bank_months_count": 9,
  "has_other_cards": 0,
  "proposed_credit_limit": 1500.0,
  "foreign_request": 0,
  "source": "INTERNET",
  "session_length_in_minutes": 16.224843433978073,
  "device_os": "linux",
  "keep_alive_session": 1,
  "device_distinct_emails_8w": 1
}
```

**Response `200 OK`** (sesuai `MLops 3.pdf` — Response `case_A`):
```json
{
  "model_name": "fraud-hgb",
  "model_version": "39a31894a7ab",
  "fraud_score": 0.01234567890123456,
  "is_fraud": false,
  "threshold": 0.05355479279979993
}
```

**Keterangan Field Response:**
- `model_name`: Nama model (`"fraud-hgb"`).
- `model_version`: Hash versi artefak model `.joblib` (12 karakter pertama SHA-256).
- `fraud_score`: Probabilitas penipuan hasil `model.predict_proba(X)[:, 1]` (`0.0` – `1.0`).
- `is_fraud`: Keputusan klasifikasi (`true` jika `fraud_score >= threshold`, selain itu `false`).
- `threshold`: Ambang batas klasifikasi dari `models/fraud_model_meta.json` (dikunci pada target FPR ≤ 5%).

**Error Responses:**
- `401 Unauthorized`: Header `x-api-key` kosong atau tidak sesuai.
- `422 Unprocessable Entity`: Tipe data salah atau fitur wajib tidak dikirim.
- `503 Service Unavailable`: Artefak model belum termuat.
