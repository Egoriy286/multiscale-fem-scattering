# Сравнение с P1

Для сборки рукописи запустите дважды pdflatex main.tex в каталоге с классом журнала и рисунками. Готовые рисунки включены в архив.

Для повторения численных экспериментов используйте каталог paper/eem_p1 в исходном проекте с окружением .venv, пакетом eem и локальными наборами data/scattering_k0_{2,6,20}. Данные и обученные модели в архив не входят. Файл eem/multiscale-sno/bands.py создаёт исходные модели трёх диапазонов. Повторное обучение может немного изменить результаты.

    export PYTHONPATH=../..
    export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    source ../../.venv/bin/activate
    python verify.py
    python solve.py
    python extra.py
    python mesh.py > mesh.log
    python modes.py > modes.dat
    python report.py > report.log
    python diagrams.py
    python plots.py

errors.csv содержит индивидуальные ошибки в процентах. Нулевой seed обозначает детерминированный расчёт или проекцию. В report.log после метода приведены среднее, медиана, 95-й процентиль, максимум по полям и средние отдельных запусков. В mesh.csv три последних столбца соответствуют Er, Eh и E* в процентах. Столбцы modes.dat задают k, число мод, размер системы и ошибку в процентах. Ноль мод обозначает билинейный контроль. В check.log записаны проверки P1 на девяти полях.
