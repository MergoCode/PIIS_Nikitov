# Лабораторна робота №3: Автоматизація збірки та розгортання ML-сервісу (CI/CD у GitHub Actions)

[![ml-pipeline](https://github.com/MergoCode/PIIS_Nikitov/actions/workflows/ml-pipeline.yml/badge.svg)](https://github.com/MergoCode/PIIS_Nikitov/actions/workflows/ml-pipeline.yml)

**Тема:** Автоматизація збірки та розгортання ML-сервісу: CI/CD-пайплайн у GitHub Actions (навчання в Docker, артефакти, перевірка моделі, публікація образу).  
**Мета:**
1. Побудувати багатоетапний CI/CD-пайплайн (`lint` → `train` → `verify` → `build-push`) у GitHub Actions.
2. Винести навчання моделі в окремий контейнер (`target: trainer`) зі збереженням артефактів (`model.pt`, `labels.json`, `metrics.json`, `train.log`) через volume.
3. Автоматизувати перевірку моделі на еталонних аудіозразках (`samples/expected.json`), контроль якості (`MIN_ACCURACY`), вимірювання затримок (`latency`) та формування звіту у `Job Summary`.
4. Налаштувати тригери (`pull_request`, `push`, `workflow_dispatch`), публікацію образу в GitHub Container Registry (`ghcr.io`), захист гілки `main` та безпечну роботу з правами `GITHUB_TOKEN`.

---

## 1. Структура проєкту

```text
ProjectIntegration/
├── .github/
│   └── workflows/
│       └── ml-pipeline.yml    # Багатоетапний CI/CD-пайплайн (lint → train → verify → build-push)
├── artifacts/                 # Локальний/CI каталог артефактів моделі (ігнорується Git, входить у runtime context)
├── metrics/                   # Локальний/CI каталог метрик верифікації (ігнорується Git і Docker)
├── samples/                   # Стабільні еталонні аудіозразки поза навчальною вибіркою
│   ├── yes.wav
│   ├── no.wav
│   ├── up.wav
│   ├── down.wav
│   └── expected.json          # Очікувані класи для еталонних зразків
├── scripts/
│   ├── benchmark.py           # Вимірювання latency (mean, p50, p95) → JSON
│   ├── verify_model.py        # Перевірка /predict на еталонних зразках → JSON + код завершення
│   └── make_report.py         # Генерація зведеного звіту summary.json та report.md
├── src/
│   ├── data.py                # Обробка аудіо, Mel-спектрограми, SpeechCommands
│   ├── model.py               # Архітектура AudioCNN
│   ├── train.py               # Навчання та збереження артефактів
│   ├── evaluate.py            # Оцінка точності моделі
│   └── api.py                 # FastAPI REST-сервіс (/health, /model-info, /predict)
├── .dockerignore              # Виключення зайвих файлів (без artifacts/, щоб модель копіювалася у runtime)
├── .gitignore                 # Виключення data/, artifacts/, metrics/, *.docx
├── Dockerfile                 # Розділений на цілі trainer (ENTRYPOINT) та runtime (COPY artifacts/)
├── pyproject.toml             # Конфігурація лінтера ruff
├── requirements-api.txt       # Залежності для інференс-сервісу
├── requirements-train.txt     # Залежності для навчання моделі
└── README.md
```

---

## 2. Локальний запуск пайплайна в Docker

### 2.1. Перевірка коду лінтером
```bash
ruff check src/ scripts/
```

### 2.2. Навчання моделі у контейнері (`trainer`)
```bash
docker build --target trainer -t kws-trainer:ci .
mkdir -p artifacts
docker run --rm -v "$PWD/artifacts:/artifacts" kws-trainer:ci \
  --classes yes no up down --epochs 10 --seed 42 --out /artifacts
```

### 2.3. Збірка та перевірка інференс-сервісу (`runtime`)
```bash
docker build --target runtime -t kws-api:ci .
docker run -d --name kws -p 8000:8000 kws-api:ci

python scripts/verify_model.py --url http://localhost:8000 \
  --expected samples/expected.json --out metrics/verify.json

python scripts/benchmark.py --url http://localhost:8000 \
  --n 100 --warmup 10 --out metrics/latency.json

python scripts/make_report.py --metrics metrics/ --out metrics/report.md
```

### 2.4. Запуск опублікованого образу з GHCR
```bash
docker pull ghcr.io/mergocode/piis_nikitov/kws-api:latest
docker run -d --name kws-prod -p 8000:8000 ghcr.io/mergocode/piis_nikitov/kws-api:latest
curl -f -X POST -F "file=@samples/yes.wav" http://localhost:8000/predict
```

---

## 3. Архітектура CI/CD-пайплайна (`.github/workflows/ml-pipeline.yml`)

```text
pull_request / push / workflow_dispatch
                 │
                 ▼
  lint ──► train ──► verify ──► build-push
             │          │            │
             ▼          ▼            ▼
          артефакт   артефакт     образ у GHCR
           model      report     (push у main або
                                  push_image=true)
```

| Job | Призначення | Вхідні дані | Вихідні результати |
| :--- | :--- | :--- | :--- |
| `lint` | Статична перевірка стилю і синтаксису (`ruff check src/ scripts/`) | Код репозиторію | Статус перевірки |
| `train` | Збірка образу `trainer` та навчання моделі через `docker run` зі збереженням логу | `EPOCHS`, `--seed 42` | Артефакт `model` (`model.pt`, `labels.json`, `metrics.json`, `train.log`) |
| `verify` | Збірка `runtime`-образу з артефактів, старт контейнера, golden-sample тест, quality gate (`MIN_ACCURACY`), benchmark, звіт | Артефакт `model` | Артефакт `report` (`verify.json`, `latency.json`, `summary.json`, `service.log`, `report.md`) + Job Summary |
| `build-push` | Авторизація в GHCR через `GITHUB_TOKEN`, тегування (`sha-<commit>`, `latest`) та публікація `runtime`-образу | Артефакт `model` | Образ `ghcr.io/mergocode/piis_nikitov/kws-api` |
