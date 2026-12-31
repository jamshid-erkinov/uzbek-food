# Which Central Asian dish is this?

Take a photo of a dish. The app names one of 42 dishes: plov, samsa, manty, lagman and others.

<img src="docs/screenshot.jpg" width="360" alt="The app on a phone">

| 2,698 test photos, 42 classes | Correct | Macro F1 |
|---|---|---|
| Only colours (64-colour histogram + logistic regression) | 25.9% | 22.2 |
| EfficientNet-B0 | **87.4%** | **85.6** |

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python fetch.py                  # downloads the model, 16 MB, once
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To run the tests, open the notebook or train again:

```bash
pip install -r requirements-train.txt
pytest
python train/train.py
```

`train/train.py` needs a graphics card (about 40 minutes on a Tesla T4). The notebook works on a CPU.

## Data

Central Asian Food Dataset, A. Karabay and others, ISSAI, Nazarbayev University, 2023, CC BY-NC 4.0 (non-commercial): https://issai.nu.edu.kz/cafd/

## Limits

Names come from the data set, made in Kazakhstan. Kinds of the same dish are confused (lagman with and without soup, kinds of shashlik). Any photo gets one of the 42 names.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/uzbek-food
