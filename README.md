# PDC Assignment 2 — Food-101 classifier with Jenkins retraining

Layout:

- `config/<roll>.json` — personal split config (from the instructor's email)
- `split.py` — stratified 70/20 split (Appendix A, unchanged)
- `data/` — grader-pushed batches (`batch_01.csv`: `image_id,label`)
- `kaggle/` — `train.py` (first run = ImageNet ResNet-50, 15 epochs; later runs = 5 epochs on batch + 30k train images) and `kernel-metadata.json` (T4 x2, internet on, Food-101 + batch + checkpoint datasets)
- `app/` — Flask app: `GET /accuracy` (reads `metrics.json`), `POST /predict` (multipart field `image`)
- `Dockerfile` — packages the app with `model.pt`, `metrics.json`, `classes.txt`
- `ci/jenkins-build.sh` — Jenkins Freestyle "Execute shell" step (batch check → Kaggle train → gate → build/push → redeploy)

Images are never stored in this repo; they are read from the Food-101 Kaggle dataset.
Kaggle and Docker Hub credentials are kept in Jenkins Credentials.
