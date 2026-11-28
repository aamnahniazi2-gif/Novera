# Novera
# StyleSearch AI (NOVÉRA)

A visual fashion retrieval and recommendation app. Upload a garment photo (even a blurry mobile one) and the system enhances it, finds visually similar catalog products, and recommends complementary items to **Complete the Look**.

**Course:** Artificial Intelligence (CSL 411), BSE-5(B)
**University:** Bahria University, Karachi Campus, Department of Software Engineering
**Instructor:** Engr. Reema Qaiser Khan | **Lab instructor:** Engr. Aamana

## Team

| Member | Enrollment | Role |
|---|---|---|
| Aamnah Attariah (Team Lead) | 02-131242-041 | Data and Search |
| Kanwal Bibi | 02-131242-065 | Recommender and UI |
| Iffat Batool | 02-131242-126 | Deep Learning and Vision |

## Features

- **Image enhancement:** 4x super-resolution with pretrained Real-ESRGAN (SRGAN family) for low-quality queries
- **Background processing:** OpenCV GrabCut to separate the garment from the background
- **Colour extraction:** KMeans dominant colours mapped to colour names
- **Visual features:** pretrained ResNet50 (2048-d embeddings, L2 normalised)
- **Similarity search:** FAISS inner product (cosine similarity), Top-5 results
- **Classification:** SVM (RBF) and a CNN head on ResNet50 features for product category and style (Casual, Formal, ...)
- **Complete the Look:** cross-category recommendations (shoes, jewellery, bags, watches, eyewear) filtered by colour compatibility, usage and gender metadata
- **Web app (Streamlit):** login with admin and user roles, dark and light mode, saved looks, history, model insights and an admin panel

## Pipeline

```
Upload -> validate -> (SRGAN if low resolution) -> GrabCut + colours
       -> ResNet50 embedding -> FAISS Top-5
       -> SVM category and style -> Complete the Look
```

## Results

Evaluation: 300 random queries (seed 42) on a 5,000-image subset of the catalog. A retrieved item counts as relevant when its `articleType` matches the query. Degraded queries: resized to 80 px, Gaussian blur (sigma 1.2), noise (sigma 8), JPEG quality 40.

### Retrieval, Precision@5

| Pipeline | Precision@5 |
|---|---|
| Clean query (reference) | 0.753 |
| Degraded, no enhancement | 0.270 |
| Degraded + SRGAN enhancement | 0.421 |

Enhancement improves Precision@5 by 15.1 percentage points over the degraded baseline, but does not reach the clean-query level.

### Classification accuracy (held-out 20%)

| Task | SVM (RBF) | CNN head |
|---|---|---|
| articleType (34 classes) | 89.4% | 89.7% |
| usage / style (4 classes) | 91.3% | 89.5% |

## Dataset

[Kaggle Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) (`styles.csv` and product images). The dataset is **not** included in this repository. Download it and place it as:

```
dataset/
  images/        (product images, {id}.jpg)
  styles.csv
```

## Repository structure

```
app.py                       Streamlit application
StyleSearch_clean.ipynb      Notebook: data prep, embeddings, FAISS, SVM/CNN, SRGAN evaluation
requirements.txt
.gitignore
```

Large generated files (`*.npy`, `*.faiss`, `*.pkl`, `*.pt`, `*.pth`) and user data (`users.json`, `history.json`, `favorites.json`) are not committed.

## Installation and usage (Google Colab, recommended)

1. Upload the dataset to Google Drive, e.g. `My Drive/Fashion_AI_Stylist/dataset/`.
2. Open `StyleSearch_clean.ipynb` in Colab and select **Runtime, Change runtime type, T4 GPU**.
3. Run the notebook sections in order. They create these files in `Fashion_AI_Stylist/outputs/` on Drive:
   - `catalog_clean.csv`, `catalog_embeddings.npy`, `catalog.faiss`
   - `svm_articleType.pkl`, `svm_usage.pkl`, `RealESRGAN_x4plus.pth`
   - `precision_comparison.csv`
4. Upload `app.py` to the same `outputs` folder on Drive.
5. Run the notebook's Streamlit section. It copies `app.py`, starts Streamlit and prints a public `trycloudflare.com` link. Open that link in your browser.

Embedding extraction is resumable: if Colab disconnects, re-run the embedding cell and it continues from the last saved chunk.

### Local run (advanced)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Before running locally, change `OUT_DIR` at the top of `app.py` to the folder that holds the generated files. `catalog_clean.csv` stores absolute image paths from Colab, so regenerate it locally or rewrite its `image_path` column.

## Default accounts

On first start the app creates two accounts:

| Role | Username | Password |
|---|---|---|
| Admin | `admin` | `Admin@123` |
| User | `demo` | `Demo@123` |

**Change these passwords from Settings after the first login.** New users can register from the login page. Passwords are stored as salted PBKDF2 hashes.

## Limitations

- Recommendation quality depends on the completeness and accuracy of the catalog images and metadata.
- Enhancement cannot recover details that were never in the original photo, and a GAN may invent plausible but wrong details.
- GrabCut and colour extraction do not work equally well for every garment, background or pattern. Photos that contain a person can leak skin tones into the colour palette.
- Results are limited to the selected catalog subset (5,000 images). Commercial-scale performance is not assumed.
- The SRGAN stage uses pretrained Real-ESRGAN weights; no GAN was trained from scratch.

  ## Project Files & Dataset

The complete project dataset, trained AI models, and generated output files are available on Google Drive.

**[Access Project Files on Google Drive](https://drive.google.com/drive/folders/1c67toFuQHU_cScMrs-6IHJ6bl3LSCMBS?usp=sharing)**

The source code and project notebook are available in this GitHub repository.

## Business rules covered

| Rule | Where |
|---|---|
| BR-01 validate uploads | file type filter and image decode check in `app.py` |
| BR-02, BR-03 preprocessing, embedding and comparison with catalog | enhance, ResNet50, FAISS |
| BR-04 up to five similar items | Top-5 search |
| BR-05 complementary categories | `target_categories()` |
| BR-06 colour, style and usage filters | `complete_look()` |
| BR-07 error message when image cannot be processed | upload error handling |
| BR-08 with vs without enhancement | Precision@5 comparison, Model Insights page |

## References

1. Kaggle, "Fashion Product Images Dataset."
2. C. Ledig et al., "Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network," CVPR 2017.
3. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016.
4. OpenCV documentation, https://docs.opencv.org/
5. FAISS, https://github.com/facebookresearch/faiss
6. scikit-learn, Support Vector Machines, https://scikit-learn.org/stable/modules/svm.html
7. Streamlit documentation, https://docs.streamlit.io/
8. X. Wang et al., "Real-ESRGAN," https://github.com/xinntao/Real-ESRGAN
