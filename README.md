# Multiscale FEM Scattering

**GMsFEM и спектральные нейрооператоры для двумерного рассеяния волн.**

Проект объединяет комплексный P1 FEM, локальную многомасштабную редукцию GMsFEM и три обучаемые модели: **SVD-SNO v2, Chebyshev-SNO и FNO**. Основной neural-эксперимент использует одну фиксированную среду и проверяет предсказание для удержанных частот и направлений падающей волны.

[Саммари проекта](SUMMARY.md) · [Учебный маршрут GMsFEM](gmsfem/docs/learning_path.md) · [Методы и результаты](neural_operator/docs/operator_revision.md) · [Статья (рус.)](paper/2026_ru/main.pdf) · [Article (EN)](paper/2026_en/main.pdf)

## Расширенная статья 2026: русская и английская версии

[Русская версия (PDF)](paper/2026_ru/main.pdf) ·
[English version (PDF)](paper/2026_en/main.pdf) ·
[Описание и сборка (RU)](paper/2026_ru/README.md) ·
[Build notes (EN)](paper/2026_en/README.md).

Расширенная версия статьи `paper/eem_fixed` сравнивает три нейрооператора на
одной фиксированной среде: многомасштабный MS-POD-SNO с комплексным POD-базисом,
одноветвевой SVD-SNO с раздельными вещественными базисами и FNO на регулярной
сетке. Для каждого метода отдельно измерены ошибка ортогональной проекции
эталонных полей и ошибка прогноза коэффициентов, что разделяет ограничение
пространственного базиса и погрешность обученного оператора. Диапазон волнового
числа расширен до $k\in[0{,}1;6]$ и $k\in[0{,}1;20]$ (до 3600 P1-полей, 150 и
300 тестовых частот); дополнительно приведены сравнение активаций GELU/sin,
анализ по компонентам и проверка сеточной чувствительности эталона.

На тестовых выборках MS-POD-SNO даёт среднюю ошибку 2,97% при $K=6$ и 8,30% при
$K=20$ (SVD-SNO — 53,95% и 45,26%, FNO — 39,11% и 57,27%). Это результат одного
запуска, без оценок разброса по инициализациям. При $k=20$ погрешность самого
эталона на сетке $h=0{,}02$ существенна (до 90,10% относительно расчёта на
617 705 узлах), поэтому абсолютные высокочастотные ошибки следует читать с
этой оговоркой.

Обе версии собраны из `main.tex` и `results.tex` в своих каталогах и используют
общие CSV-результаты; сборка — двумя проходами `pdflatex`.

## Новая статья и проверка SNO

[Новый препринт в стиле ICML](paper/new_paper/main.pdf) ·
[Правила научного стиля и работы](paper/new_paper/README.md) ·
[Аудит реализации](paper/new_paper/AUDIT.md).

Версия от 13 ноября 2026 года объединяет завершённый опыт с одной общей
SVD-SNO на k∈[0.1,4], сравнение с четырьмя GMsFEM и отдельные диагностики
представления и экстраполяции. На 424 общих test-запросах mean ошибки полного
поля равны 2,3656% у SNO и 3,2439% у GMsFEM 20×20 Type 2; при этом GMsFEM
имеет лучшую медиану и меньшую ошибку на 285 из 424 запросов.

Для новой статьи заново загружены все 424 предсказания и проверены формула
FEM-loss, физические частотные splits и SHA256. В коде представлены SVD-SNO,
Chebyshev-SNO и FNO; отдельной реализации Convolutional Neural Operator (CNO)
нет. Препринт использует официальный ICML-шаблон и не является публикацией
или принятой статьёй ICML. Предыдущая статья сохранена.

**English overview.** Research code for 2D heterogeneous Helmholtz scattering: complex-valued finite elements, generalized multiscale finite elements, POD/SVD coefficient-space SNO, Chebyshev spectral operators, and Fourier Neural Operators. The retained neural study evaluates held-out wave parameters in one fixed physical medium.

## Задача и метрика

Область Ω=[−2,2]² содержит 24 допустимых круговых включения. Материалы описываются положительными скалярами α и n; A=αI. Для падающей волны uⁱ=exp(ik d·x) полное поле uᵗᵒᵗ=uⁱ+uˢ удовлетворяет

$$\nabla\cdot(\alpha\nabla u^{tot})+k^2nu^{tot}=0.$$

Решается рассеянное поле uˢ с поглощающим условием первого порядка на внешней границе. Контрастная слабая правая часть учитывает материальные интерфейсы. [Вывод постановки](gmsfem/docs/method.md).

Основная neural-метрика — относительная комплексная P1 FEM L2-норма с согласованной матрицей масс M:

$$e_M=\sqrt{(\hat u^s-u^s)^*M(\hat u^s-u^s)}\,/\,\sqrt{(u^s)^*Mu^s}.$$

Re и Im восстанавливаются моделью; Abs вычисляется из комплексного результата. Ошибка модуля и комплексная ошибка различаются. [Формулы методов](neural_operator/docs/methods.md).

## Новый план: глубокая SNO на нескольких средах

[Согласованный протокол](experiments/deep_sno_multimedia/PLAN.md): независимые исследователь и архитектор, агент-судья, бюджет до 10000 FEM-решений, nested scout и depth 3/6/12 с контролем числа параметров. [Planning CLI](experiments/deep_sno_multimedia/plan.py) проверяет metadata и бюджет; генерация и обучение нового опыта ещё не выполнены.

## Сохранённый neural-эксперимент

Одна среда, k∈[1,2], 1000 частот × 8 направлений = **8000 FEM-полей** на 3221 узле. Split по частотным группам: **5360/1360/1280** полей train/validation/test. Базисы и нормировки строятся по train; ранги и checkpoints выбираются по validation.

| Модель | Mean test FEM L2 | p95 | Параметры | Выполнено / лучшая эпоха |
| --- | ---: | ---: | ---: | ---: |
| SVD-SNO v2 | **0,9475%** | 1,6534% | 4022 | 165 / 115 |
| FNO | **1,6599%** | 1,9505% | 445010 | 142 / 92 |
| Chebyshev-SNO | **7,9364%** | 9,8811% | 2426 | 200 / 199 |

Все три метода сохранены. SNO v2 и Chebyshev обучены заново; существующий FNO повторно проверен текущим CPU-кодом. Ошибки проверены по всем 1280 test-полям. Конфигурации, SHA256, повторная загрузка и ограничения: [отчёт](neural_operator/docs/operator_revision.md), [JSON](neural_operator/docs/operator_revision.json), [FNO provenance](neural_operator/docs/fno_static_low_verification_2026-11-08.json).

У SNO постоянные материалы дают нулевые входные POD-ранги: сеть учит зависимость поля от k и направления. Эта оценка не проверяет новые материалы. У Chebyshev с 8×8 модами измеренный mean validation decoder floor равен 7,6143%; увеличение числа эпох само по себе не устраняет ограничение пространства. Разные размеры моделей и устройства не задают равный вычислительный бюджет. Ошибки относятся к FEM-меткам, а не к аналитическому решению PDE.

Старые экспериментальные серии удалены целиком из текущего дерева репозитория: их отчёты, снимки результатов, рисунки и сохранённые notebook outputs не входят в публикационный комплект. [Состав оставшихся данных](neural_operator/docs/dataset_audit.md).

## GMsFEM: проверяемая редукция

Для сохранённой серии `notebook`, k=1, fine FEM содержит **17549 неизвестных**. Type 2 с 16 модами на крупную вершину даёт:

| Крупная сетка | Неизвестных | Комплексная L2 полного поля к fine FEM |
| --- | ---: | ---: |
| 10×10 | 1936 | 0,5092% |
| 20×20 | 7056 | 0,1696% |

Это отдельная материальная постановка и ошибка редукции к той же тонкой сетке. [Сохранённый отчёт](gmsfem/results/notebook/report.md), [учебный маршрут с самопроверкой](gmsfem/docs/learning_path.md), [численная ревизия](gmsfem/docs/audit.md).

## eem: пакет «модель + солвер + датасет»

[eem/](eem/README.md) — единый пакет с собственным API: мелкомасштабная
модель ([`eem/fem/model.py`](eem/fem/model.py)) с чтением сетки через gmsh и
physical surfaces ([`eem/fem/readers.py`](eem/fem/readers.py)), солвер с
LU-кэшем ([`eem/fem/solver.py`](eem/fem/solver.py)), GMsFEM-редукция
([`eem/fem/multiscale.py`](eem/fem/multiscale.py)), генерация датасетов в
[`data/`](data/README.md) и нейрооператор: POD-энкодер ([`eem/pod/`](eem/pod)),
спектральный SNO ([`eem/sno/`](eem/sno)), многомасштабный `MultiscaleSNO`
([`eem/multiscale-sno/`](eem/multiscale-sno/README.md)) и сборка
encoder → model → decoder с обучением ([`eem/models/`](eem/models)). Методичка с выводом формул (версия 1.0: расширенная библиография, кривые обучения, data efficiency, профили ошибки и parity-графики) —
[`eem/manual/main.pdf`](eem/manual/main.pdf), карта кода —
[`eem/architecture.md`](eem/architecture.md).

```bash
make docker-up
make eem-data        # data/scattering_100x8: 100 частот × 8 направлений
make eem-multiscale  # крупные (GMsFEM) поля в том же каталоге
make eem-inspect
make eem-test        # 68 тестов: FEM, датасет, POD/SNO/MultiscaleSNO, multi-seed артефакты
make eem-train       # обучить POD+SNO на data/scattering_100x8 (~25 с CPU)
make eem-manual      # методичка: графики + LaTeX → eem/manual/main.pdf
make eem-notebooks   # исполнить пять ноутбуков самопроверки
```

Нейрооператор в ноутбуке: [`eem/notebooks/sno_check.ipynb`](eem/notebooks/sno_check.ipynb).
Инференс по сохранённому запуску — без датасета и без FEM:

```bash
python3 -m eem.models predict --run data/runs/sno --k 1.0:2.0:11 --theta 0:6.283185307179586:8
```

В ноутбуке: [`eem/notebooks/inference.ipynb`](eem/notebooks/inference.ipynb)
(`make docker-up` → <http://127.0.0.1:8888>) — поле по `k`/`θ` с ползунками,
сетка частот × направлений, карты ошибок, экспорт `npz`.
Есть и вариант SVD-SNO: `OperatorConfig(spatial_basis="svd")` — раздельные
базисы `Re u`/`Im u` (`eem.pod.SVDBasis`), test mean **0,520 %** на тех же
24 слотах.

Многомасштабный SNO с `J` ветвями и обучаемыми масштабами входа:
[`eem/multiscale-sno/run.py`](eem/multiscale-sno/run.py), ноутбук
[`eem/multiscale-sno/multiscale_sno.ipynb`](eem/multiscale-sno/multiscale_sno.ipynb)
и руководство [`eem/multiscale-sno/README.md`](eem/multiscale-sno/README.md).
Активации `gelu`/`sine` переключаются `OperatorConfig(activation=...)`;
на `data/scattering_100x8` GELU оказалась заметно лучше `sine`
(подробности и ограничения — в руководстве). Численные результаты для
`k∈[0,2]`, `[0,6]`, `[0,20]` (три независимых eem-датасета) и обсуждение
ограничения среднего/высокого диапазона — в
[`eem/multiscale-sno/README.md`](eem/multiscale-sno/README.md).

На fine-support данных `highk_svd_gmsfem` (122 137 узлов, rank 192; метки
и POD — highk, веса eem-модели обучены с нуля на трёх seed) test mean ± SD
равен 2,57 ± 0,39% / 2,15 ± 0,47% / 3,13 ± 0,41% на
`k∈[0,2]` / `[0,6]` / `[0,20]`; highk prior+transfer — 1,71 ± 0,14% /
1,16 ± 0,16% / 1,88 ± 0,33%. Это снижает POD-ограничение грубосеточного
протокола, но сравнение не выровнено по эпохам и параметрам
(highk обучалась 1000 эпох и содержит prior-блок).

Измеренный baseline на `data/scattering_100x8`: POD rank 24 + SNO
(`width=64`, `depth=4`, `modes=24`, 150 эпох, три seed) даёт на test mean
**0,574 ± 0,027 %** относительной L2-ошибки поля (медиана 0,509 %, p95
1,027 %) против **2,51 %** у GMsFEM 10×10 Type 2 M=16 на тех же запросах;
ошибка POD-проекции при `rank=24` — 0,011 %.

Самому проверить результаты в Jupyter:
[eem/notebooks/fem_check.ipynb](eem/notebooks/fem_check.ipynb) (сетка, поля,
невязки, независимое решение DOLFINx/PETSc, GMsFEM-базис и сходимость) и
[eem/notebooks/dataset_check.ipynb](eem/notebooks/dataset_check.ipynb)
(генерация, split, аудит меток, ошибки крупной редукции). Рисунки —
`eem.viz`, проверки — `eem.verify` (`verify.run_all` печатает таблицу
OK/FAIL с числами и допусками).

Сборка матриц и правая часть совпадают с независимой сборкой DOLFINx/UFL до
`1e-14`; поле на эталонной сетке воспроизводит сохранённый эталон
`gmsfem/results/notebook/fields.npz` с относительной L2-ошибкой `1.8e-14`, а
GMsFEM-поля для `n=10/20`, Type 1/2, `M=4/8/16` — до `1e-13`. Генерация
возобновляемая: поля пишутся по группам частот, `dataset_info.json` появляется
только после завершения и содержит sha256 всех файлов. Детали и команды:
[eem/README.md](eem/README.md).

## Запуск и быстрая проверка

Все команды выполняются из корня репозитория, в одном MPI-процессе.

Docker-образ теперь включает complex FEM и PyTorch. Для полного цикла
эксперимента на 100 FEM-примерах:

```bash
make docker-build
make docker-up
make pipeline
```

[Пайплайн, возобновление обучения и GitHub Actions](docs/PIPELINE.md).
`make status` показывает текущую стадию; `EXPERIMENT=shared_sno_gmsfem`
выбирает завершённый опыт с общей SNO вместо MscaleFNO.

Отдельный [multiscale POD/SVD-SNO эксперимент](experiments/mscale_sno_100/README.md)
сравнивает обычные SNO GELU/sine и масштабированные SNO-ветви с GMsFEM Type 1/2
на общих 100 FEM-полях и splits 70/15/15 из `mscale_fno_100`. Базис строится
только по train в согласованной FEM-метрике. Запуск:
`make pipeline EXPERIMENT=mscale_sno_100`; готовые данные и baseline
переиспользуются с проверкой SHA256, что явно фиксируется в новом каталоге.

[Серия 400/600/800/1000 train-примеров](experiments/multiscale_sample_study/README.md)
использует 1200 заново рассчитанных FEM-полей, общие 100 validation и 100 test,
четыре обычных/multiscale SNO/FNO и три seeds. Обучение и выбор checkpoint
используют единую consistent FEM L2-loss. Команды: `make sample-study` и
`make sample-status`; завершённые результаты отделены от промежуточных кривых.

```bash
docker compose up -d --build dolfinx-complex

docker compose exec -T dolfinx-complex python3 -m gmsfem.learning verify
docker compose exec -T dolfinx-complex python3 -m neural_operator.run data --band low --dry-run

docker compose exec -T dolfinx-complex python3 -m unittest discover -s gmsfem/tests -v
docker compose exec -T dolfinx-complex python3 -m pytest neural_operator/tests -q
```

Для воспроизведения neural-эксперимента после клонирования:

```bash
docker compose exec -T dolfinx-complex python3 -m neural_operator.run data --band low --dataset neural_operator/data/static_low_frequency_1000x8

docker compose exec -T dolfinx-complex python3 -m neural_operator.run train --band low --method svd --pod-method randomized --epochs 200 --sno-architecture-version 2 --output neural_operator/runs/revision_2026-11-08/static_low

docker compose exec -T dolfinx-complex python3 -m neural_operator.run train --band low --method chebyshev --pod-method randomized --epochs 200 --resolution 32 --modes 8 --output neural_operator/runs/revision_2026-11-08/static_low
```

FNO и все подробные настройки: [neural README](neural_operator/README.md). Данные и веса — локальные генерируемые артефакты в игнорируемых `data/` и `runs/`; Git хранит исходники, компактные результаты и доказательства проверки. Для другой конфигурации используйте новый каталог результатов.

## Карта проекта

| Путь | Назначение |
| --- | --- |
| [SUMMARY.md](SUMMARY.md) | Научное и практическое саммари |
| [Датасеты для агентов](docs/datasets/README.md) | Активные наборы, контрольные суммы и восстановление из Google Drive |
| [gmsfem/](gmsfem/README.md) | FEM, snapshots, локальный спектр, глобальная проекция, учебные примеры |
| [eem/](eem/README.md) | Пакет: модель МКЭ, солвер, GMsFEM-редукция, генерация датасетов в `data/` |
| [data/](data/README.md) | Локальные датасеты решений `eem` (генерируются, не коммитятся) |
| [neural_operator/](neural_operator/README.md) | Общие данные, три метода, обучение и inference |
| [templates/](templates/README.md) | Лабораторные 4 и 6: блоки, подсетки и окрестности |
| [paper/2026_ru/](paper/2026_ru/README.md), [paper/2026_en/](paper/2026_en/README.md) | Расширенная статья (RU/EN), рисунки, проверка и воспроизведение |
| [llms.txt](llms.txt) | Краткий индекс для исследовательских агентов |

Шаблон лабораторной 4 и Legacy-вариант лабораторной 6 требуют DOLFIN 2019; основной workflow работает в complex DOLFINx/PETSc. Локальные реализации адаптируют методы к геометрии проекта. Методологические источники: [GMsFEM](https://doi.org/10.1016/j.cam.2022.114977), [SNO](https://arxiv.org/abs/2205.10573), [FNO](https://arxiv.org/abs/2010.08895). [Список первичных источников](neural_operator/docs/references.md).

**Автор:** Egoriy Monastyrev. **Лицензия:** [MIT](LICENSE). При цитировании указывайте commit, конфигурацию и отчёт запуска: [CITATION.cff](CITATION.cff).
