# Image prep preview

Tiny helper script: reads **`sample.jpg`** from the same folder, runs OpenCV steps (grayscale, resize, blur, threshold, normalize), and saves labeled PNG previews plus one combined grid. Uses **Python 3.8+**, **OpenCV**, **NumPy**, and **Matplotlib**.

---

## What you need

- `image_prep_preview.py`
- `requirements.txt`
- A JPEG file named **`sample.jpg`** next to the script

---

## Setup (virtual environment recommended)

A venv keeps installs off your system Python and avoids PEP 668 “externally managed” errors on some macOS setups.

### macOS / Linux

```bash
cd /path/to/this-folder
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

### Windows (Command Prompt)

```cmd
cd C:\path\to\this-folder
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
cd C:\path\to\this-folder
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## Run

With the venv **active**:

**macOS / Linux**

```bash
python3 image_prep_preview.py
```

**Windows**

```bash
python image_prep_preview.py
```

Or without activating (paths relative to this folder):

**macOS / Linux:** `.venv/bin/python image_prep_preview.py`  
**Windows:** `.venv\Scripts\python.exe image_prep_preview.py`

---

## Output

Creates **`output/`** if needed. Example files:

- `1_original.png` … `6_normalized.png`
- `4_gaussian_blur.png`, `4_median_blur.png`
- `0_full_comparison.png`

Each save prints `✅ Saved: …` in the terminal. Missing `sample.jpg` exits with a short error and no PNGs.

---

## Notes

- First Matplotlib run may build a font cache once; later runs are usually faster.
- `.gitignore` skips **`output/`** and **`.venv/`** so generated files and the environment stay local.
