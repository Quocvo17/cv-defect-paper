# Выявление дефектов упаковки по видеокадрам: сравнение детекторов и методов постобработки

**Автор:** Нгуен Куок Во, НИТУ «МИСИС», Москва, Россия.

**Аннотация.** Сравниваются YOLOv8s, YOLO11s и RT-DETR-L для обнаружения изделий с неповреждённой и дефектной упаковкой. Оценены одиночный вывод с NMS, аугментация при выводе с объединением рамок (TTA + WBF) и причинное сглаживание (EMA). Тестовые кадры взяты из поздних отрезков тех же девяти видеозаписей.

## Статья 

- [article.tex](article.tex) — редактируемый исходник и главный файл. Рядом находится неизменённый [misisarticle.cls](misisarticle.cls) из [шаблона Р. Садекова](https://github.com/sadekovlar/misis-article-latex).
- [figures/](figures/) и [results/](results/) — рисунки и материалы эксперимента. Для сборки статьи обучение не требуется.
- `example/` — неизменённый пример из шаблона, не часть статьи.

Из корня репозитория выполните `make article` (Tectonic, результат — `build/article.pdf`). Альтернатива из шаблона — два прохода XeLaTeX:

```sh
# Ubuntu: texlive-xetex texlive-latex-extra texlive-lang-cyrillic
mkdir -p build
xelatex -halt-on-error -output-directory=build article.tex
xelatex -halt-on-error -output-directory=build article.tex
```

Для сборки статьи нужны системные шрифты Times New Roman и Courier New, как в проверке шаблона. PDF передаётся отдельно. Для пересылки исходников используйте полный архив проекта: `make dist` не включает рисунки статьи.

## Данные и результаты

Исходные видеозаписи сняты на смартфон. Архив YOLO изначально содержал 2149 кадров и 2362 рамки двух классов (`normal`, `defect`). Из 277 отмеченных кадров 51 исправлен, 225 оставлены без изменений, один исключён. После проверки осталось 2148 кадров и 2360 рамок: 1403 кадра для обучения, 300 для валидации, 301 для теста и 144 исключённых буферных кадра. Результаты не характеризуют качество на новых роликах, а разметка проверена лишь частично.

[Скачать размеченные кадры и разбиение (GitHub Release, `dataset-v1`)](https://github.com/Quocvo17/cv-defect-paper/releases/download/dataset-v1/defect-frames-dataset-v1.zip). В архиве есть исправленные метки YOLO, `data.yaml` и исходное разбиение эксперимента; буферные кадры хранятся отдельно и не указаны в `data.yaml`. [Скачать девять исходных видеозаписей (Google Drive)](https://drive.google.com/drive/folders/1BKVkWBCYux-qneHIGMmxai3m230d-YRr). Архив и веса в Git не включены.

| Детектор | Режим | mAP@0,5 | mAP@0,5:0,95 | мс/кадр | кадр/с |
|---|---|---:|---:|---:|---:|
| YOLOv8s | NMS | 0,713 | 0,669 | 9,28 | 107,75 |
| YOLO11s | NMS | 0,665 | 0,638 | 11,28 | 88,64 |
| RT-DETR-L | NMS | 0,464 | 0,440 | 49,83 | 20,07 |
| YOLO11s | TTA + WBF | 0,821 | 0,782 | 49,67 | 20,13 |

EMA подняло mAP@0,5 в шести из семи сравнений, но снизило mAP@0,5:0,95 во всех семи. В [results/](results/) приведены полные таблицы (CSV, Markdown и LaTeX), разбиение по видео, аудит разметки, логи и кривые обучения, примеры детекций и график качества и задержки.

## Воспроизведение эксперимента

Чтобы использовать готовое разбиение, распакуйте архив релиза и передайте Ultralytics абсолютный путь к его `data.yaml`. Команды ниже заново готовят разбиение из исходного неотредактированного архива YOLO и не предназначены для архива релиза.

Использованы Tesla T4, Python 3.10, PyTorch 2.6.0 с CUDA 12.4, Ultralytics 8.3.181; 50 эпох, размер входа 640, пакет 8, FP32 и seed 42. Обратная операция `grid_sampler` для RT-DETR-L недетерминирована на CUDA.

```sh
cd code
mkdir -p data/source
unzip /path/to/defect_frames_labeled_yolo.zip -d data/source
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m unittest -v
python run_experiment.py --review ../results/label_review_source.tsv --output runs/paper --device 0
```

Для одного разбиения вместо обучения добавьте `--prepare-only`, укажите `--device cpu` и новую папку вывода, например `runs/audit`. Подробнее о протоколе — в [code/README.md](code/README.md).

## Лицензия

Класс шаблона `misisarticle.cls` распространяется по [LPPL 1.3c](LICENSE). Лицензия шаблона не устанавливает условия распространения статьи, набора данных или весов.
