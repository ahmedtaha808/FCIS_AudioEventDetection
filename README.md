## Team Members & Responsibilities

| Member Name | ID | Part & Features | File |
| :--- | :---: | :--- | :--- |
| احمد عمرو السيد حسين | 2022170545 | **Pre-processing & Core DSP** (WAV loading, resampling, DC removal, normalization, FFT/IFFT, STFT/ISTFT, spectral subtraction denoising, activity segmentation) | `Src/preprocessing.py` |
| انس عبد الفتاح طه الجندي | 2023170003 | **Time-Domain Analysis (All 5 Features):** `td_crest_db`, `td_log_kurtosis`, `td_log_decay_ms`, `td_env_cv`, `td_energy_entropy` | `Src/time_domain_analysis.py` |
| احمد محمد محمد طه السيد | 20201700081 | **Frequency-Domain Analysis (3 Features):** `fd_rolloff85` (85% Spectral Roll-off), `fd_hf_energy_db` (4–8 kHz High-Frequency Energy), `fd_tonal_ratio` (Spectral Tonality Ratio) | `Src/frequency_domain_analysis.py` |
| سمير طه سمير عبدالرازق | 20241700396 | **Frequency-Domain Analysis (2 Features):** `fd_flux_mean` (Mean Spectral Flux), `fd_slope` (Spectral Slope) | `Src/frequency_domain_analysis.py` |
| أحمد إبراهيم الدسوقى عواد | 20241700012 | **Temporal Pattern Analysis (First 3 Features):** `tp_onset_count` (Onset Count), `tp_ioi_cv` (Inter-Onset Interval CV), `tp_burst_dur_cv` (Burst Duration CV) | `Src/temporal_pattern_analysis.py` |
| احمد محمد رمضان الحسنين | 2023170055 | **Temporal Pattern Analysis (Remaining 2 Features):** `tp_duty_cycle` (Duty Cycle), `tp_env_period` (Envelope Repetition Period) | `Src/temporal_pattern_analysis.py` |


## How to Run the Application

### Option 1: Standalone Executable (Recommended — No Installation Required)

Double-click the pre-built executable directly:

```text
build/AudioEventDetection.exe
```

No Python or external libraries are needed.

### Option 2: Run from Source (Python 3.9+)

1. Install the required libraries from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

2. Run the application:

- **Launch the GUI:**
  ```powershell
  python main.py
  ```
- **Classify one or more WAV files from the command line:**
  ```powershell
  python main.py Dataset/Test/GlassBreaking/glass_001.wav
  ```
- **Evaluate the full `Dataset/Test` folder:**
  ```powershell
  python main.py --eval
  ```
- **Recalibrate `profiles.json` from `Dataset/Train`:**
  ```powershell
  python main.py --calibrate
  ```
- **Run unit tests and full evaluation report (accuracy + noise robustness):**
  ```powershell
  python Test/Tests.py
  ```
