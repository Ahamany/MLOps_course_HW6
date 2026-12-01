# Классификация вин с PyTorch, DVC и MLflow

Модель определяет один из трёх классов вина по 13 числовым признакам. Датасет Wine содержит 178 объектов и входит в scikit-learn. Пайплайн выгружает его в CSV и делает стратифицированное разбиение на 142 обучающих и 36 тестовых объектов с фиксированным seed. [Описание датасета](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)

Модель использует два скрытых слоя на 32 и 16 нейронов, GELU и dropout. Среднее и стандартное отклонение признаков вычисляются на обучающей выборке и сохраняются вместе с весами модели. Обучение идёт на CPU.

## Запуск

Для окружения нужны Python 3.12 и `uv`. Docker Compose запускает MLflow и RustFS локально. Если эти сервисы проекта уже работают, достаточно синхронизировать окружение и запустить DVC.

```bash
uv sync --locked
docker compose -f infra/compose.yaml up --build --wait
DVC_EXP_NAME=baseline uv run --locked dvc repro --force --no-run-cache
uv run --locked dvc metrics show
```

DVC выполняет четыре этапа из [dvc.yaml](dvc.yaml).

| Этап | Результат |
| --- | --- |
| `fetch` | `data/raw.csv` с датасетом Wine |
| `prepare` | `data/prepared/train.csv` и `data/prepared/test.csv` |
| `train` | `models/model.pt` и `models/run_id.txt` |
| `evaluate` | `metrics.json` с метриками на отложенной выборке |

Параметры находятся в [params.yaml](params.yaml). Обычный `uv run --locked dvc repro` повторяет этапы при изменении их входов или параметров. Флаги `--force --no-run-cache` запускают обучение заново и создают новый запуск в MLflow.

## Результат базового запуска

За 120 эпох модель достигла accuracy **0,9722** (35 из 36) и macro F1 **0,9710** на тестовой выборке. Точные значения записаны в [metrics.json](metrics.json), состояние этапов — в [dvc.lock](dvc.lock).

## Эксперименты в MLflow

Откройте [MLflow](http://127.0.0.1:5001) и выберите эксперимент `wine-classifier`. В каждом запуске видны гиперпараметры, история `train_loss`, Git-коммит, MD5 обучающего CSV и имя DVC-эксперимента. Этап оценки добавляет в тот же запуск `test_accuracy`, `test_f1_macro` и `test_loss`. В разделе **Artifacts** доступны `model.pt` и `metrics.json`.

Проверить влияние числа эпох можно в изолированном DVC-эксперименте. Текущие параметры и файлы рабочего дерева при этом сохраняются.

```bash
DVC_EXP_NAME=short-training uv run --locked dvc exp run --temp \
  --name short-training --set-param train.epochs=30
uv run --locked dvc exp show
```

Сравните запуски `baseline` и `short-training` в MLflow.

Если DVC 3.67.1 сообщает `UnicodeEncodeError` при `--temp`, укажите ASCII-путь к кешу DVC. Например, можно создать символьную ссылку на существующий кеш. Выполните эти команды из корня проекта один раз и повторите эксперимент.

```bash
cache_alias="$HOME/.cache/wine-mlops-homework/dvc-cache"
mkdir -p "$(dirname "$cache_alias")"
ln -s "$PWD/.dvc/cache" "$cache_alias"
uv run --locked dvc cache dir --local "$cache_alias"
```

## Хранение данных и артефактов

MLflow хранит параметры и метрики в SQLite и загружает артефакты в бакет `mlflow` в RustFS. Для кеша DVC настроен отдельный бакет `dvc`. После прогона результаты можно выгрузить в него с помощью `dvc push`.

```bash
export AWS_ACCESS_KEY_ID=wine-local
export AWS_SECRET_ACCESS_KEY=wine-local-secret
export AWS_DEFAULT_REGION=us-east-1
uv run --locked dvc push
uv run --locked dvc status --cloud
```

Для восстановления выгруженных файлов на рабочем дереве с соответствующим `dvc.lock` выполните `uv run --locked dvc pull` с теми же переменными окружения.

### Запуск без Docker

Для локального прогона можно запустить MLflow на том же порту с SQLite и локальной папкой артефактов. Запустите сервер в отдельном терминале.

```bash
uv run --locked mlflow server --host 127.0.0.1 --port 5001 \
  --workers 1 --backend-store-uri sqlite:///mlflow.db
```

После запуска сервера повторите команды DVC из раздела «Запуск». Для синхронизации DVC-кеша с бакетом понадобится работающий RustFS.
