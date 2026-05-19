# NeuroScan: Brain MRI Tumor Classification

A deep learning project that classifies brain MRI scans into four categories (glioma, meningioma, pituitary, no tumor) using a custom CNN with SE (Squeeze-and-Excitation) blocks. The repository includes training, Grad-CAM visualization, and a FastAPI inference server with a professional web UI.

## Tumor Classes
- glioma
- meningioma
- notumor
- pituitary

## Main Features
- Custom CNN + SE-Block architecture for MRI classification
- Training pipeline with stratified split and class-balanced loss
- FastAPI server for image inference (with optional MRI validation via Groq)
- Grad-CAM visual explanations

## Technologies Used
- Python 3.10+
- PyTorch, Torchvision
- FastAPI, Uvicorn
- NumPy, Matplotlib, scikit-learn
- Pillow, httpx

## Project Structure
```
.
├── README.md
├── requirements.txt
├── configs/
│   ├── settings.py
│   ├── .env.example
│   └── .gitignore
├── data/
│   ├── Training/
│   └── Testing/
├── models/
│   └── checkpoints/
├── outputs/
│   ├── training/
│   ├── gradcam/
│   ├── all_data/
│   └── model_viz/
├── src/
│   ├── analysis/
│   │   ├── all_data.py
│   │   ├── data_summary.py
│   │   ├── gradcam.py
│   │   └── plot_csv.py
│   ├── models/
│   │   └── cnn_se.py
│   └── training/
│       └── train.py
├── scripts/
│   ├── all_data.py
│   ├── data_summary.py
│   ├── gradcam.py
│   ├── model_diagram.py
│   ├── plot_csv.py
│   ├── start_server.py
│   └── train.py
└── web/
    ├── server.py
    └── static/
        └── index.html
```

Note: `configs/.gitignore` and `configs/.env.example` are placed there only to satisfy the requirement that the root contains only README.md and requirements.txt. In typical GitHub projects, those files live in the root.

## Installation
1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Setup
This repo expects the dataset structure below (not included in GitHub):

```
data/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

## Configuration
Edit `configs/settings.py` for dataset paths, image size, batch size, and training settings. For inference, you can set optional environment variables:

- `GROQ_API_KEY`: enables MRI validation
- `MODEL_PATH`: override model checkpoint path

## How to Run
### 1) Train the model
```bash
python scripts/train.py
```
Model checkpoints and metrics are saved to `models/checkpoints/` and `outputs/training/`.

### 2) Run the web server
Create a `.env` file (see `configs/.env.example`) and set `GROQ_API_KEY` if you want MRI validation.

```bash
python scripts/start_server.py
```
Open `web/static/index.html` in a browser and upload an image.

### 3) Grad-CAM analysis
```bash
python scripts/gradcam.py --input-dir data/Testing --checkpoint models/checkpoints/best_model.pth
```
Outputs are saved to `outputs/gradcam/`.

### 4) All-data prediction analysis
```bash
python scripts/all_data.py --input-dir data/Testing --checkpoint models/checkpoints/best_model.pth
```
Outputs are saved to `outputs/all_data/`.

### 5) CSV plot reports
```bash
python scripts/plot_csv.py --csv outputs/gradcam/predictions.csv
```
Outputs are saved to `outputs/gradcam/csv_plots/`.

### 6) Dataset summary
```bash
python scripts/data_summary.py --data-dir data
```

### 7) Model diagram and summaries
```bash
python scripts/model_diagram.py --output-dir outputs/model_viz
```

## Results / Outputs
- `models/checkpoints/`: model checkpoints
- `outputs/training/`: training curves and reports
- `outputs/gradcam/`: Grad-CAM images and prediction CSV
- `outputs/all_data/`: batch prediction CSV and plots
- `outputs/model_viz/`: architecture diagram and parameter summaries

## Notes on Safety
This project is for research and educational purposes. It is not a medical diagnostic tool and must not be used for clinical decisions.
