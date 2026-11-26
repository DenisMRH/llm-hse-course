# ДЗ 7. Квантизация и дистилляция

[Отчёт](report.md), [ноутбук](homework_compression_student.ipynb), [результаты экспериментов](artifacts_compression_hw).

Модель получает голосовую команду на русском и возвращает её намерение (`intent`) и параметры (`slots`). Для всех запусков я взял одну выборку из 256 примеров MASSIVE dev с сидом 42. Учителем была Qwen3-32B. Как ученика дообучал исходную Qwen3-1.7B.

## Как проверить результаты

Версии пакетов указаны в первой ячейке с кодом. Если в папке с результатами есть `comparison.csv`, ноутбук берёт сохранённые ответы и эталоны из dev и заново считает пять метрик без обучения.

Для полного повторного запуска задайте переменную HW7_ARTIFACTS с именем пустой папки и выполните все ячейки по порядку. Для учителя в BF16 использовалась одна A100 с 80 ГБ памяти. Ноутбук скачает закреплённые ревизии моделей, MASSIVE и WikiText.

## Чекпоинты и данные

Веса лежат в Git LFS. Для загрузки запустите обе команды из корня репозитория.

    git lfs install
    git lfs pull --include="hw7/artifacts_compression_hw/**/*.safetensors"

В `quantized` лежат семь моделей. При упаковке я сохранил одинаковые входные и выходные веса один раз. Остальные тензоры разложил по файлам safetensors без изменения значений. Лучшего ученика можно загрузить из `student_sft` через `AutoModelForCausalLM.from_pretrained`.

Команда Qwen выпустила исходные веса [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) и [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) под [Apache 2.0](licenses/Qwen-Apache-2.0.txt). Из этих весов я получил квантизированные модели и ученика. Команды и эталоны взял из [MASSIVE, Amazon Science](https://huggingface.co/datasets/AmazonScience/massive) с лицензией [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Контрольную калибровку сделал на train из [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext).
