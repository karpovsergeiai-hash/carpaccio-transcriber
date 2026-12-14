# Как выбрать и скачать модель

[Скачать программу](README.md) · [Первый запуск и очередь](ИНСТРУКЦИЯ.md) · [Облачные ключи и тарифы](CLOUD.md) · [Работа с ИИ](AI.md)

## Хочу получить текст на русском

Оставьте **«Локально (GPU/CPU)» → «GigaAM v3 E2E RNNT»**. Мастер скачивает эту модель сам и сверяет контрольные суммы. После установки можно отключить интернет. Не нужны ни регистрация, ни ключ API, ни отдельная видеокарта.

GigaAM разбивает длинную запись на фрагменты с речью и расставляет знаки препинания. Результат — текст с абзацами. Модель не подписывает, кто произнёс каждую фразу. Если собеседники говорят одновременно, проверьте этот момент по звуку.

## Хочу попробовать Whisper

1. Сохраните на компьютер [короткую запись для проверки](https://github.com/karpovsergeiai-hash/carpaccio-transcriber/raw/main/demo/sound-check.wav). Можно взять и свой фрагмент на минуту с именами, числами и сложными словами.
2. Добавьте запись в окно и оставьте локальный режим. В списке **«Модель»** выберите **Whisper Large V3 Turbo** или **Whisper Large V3**.
3. При необходимости заполните **«Имена и термины (необязательно)»**. Например, `Вероника Сомова, Иннополис, PostgreSQL, Карпаччо`. Пишите слова так, как они должны выглядеть в тексте. Это подсказка для распознавания, она не гарантирует точное написание.
4. Нажмите **«Начать транскрибацию»**. Загрузка начинается при обработке первой записи. Простое переключение списка ничего не скачивает. Оставьте интернет включённым и дождитесь появления TXT. На медленном соединении первый запуск может быть заметно дольше следующих.
5. Если собираетесь работать без интернета, отключите сеть и повторите тест. Каждая модель загружается отдельно. Для перехода обратно на GigaAM достаточно выбрать её в списке.

| Модель | Размер загрузки |
| --- | --- |
| [GigaAM v3](https://github.com/salute-developers/GigaAM) | ≈ 449 МБ при установке |
| Whisper Large V3 Turbo | ≈ 1,6 ГБ при первом запуске |
| Whisper Large V3 | ≈ 3,1 ГБ при первом запуске |

Объёмы округлены по размеру основных файлов весов. Дополнительно скачиваются настройки и словари. На Windows используются [Large V3](https://huggingface.co/Systran/faster-whisper-large-v3) и [Turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) для faster-whisper. На Mac с чипом Apple используются [Large V3](https://huggingface.co/mlx-community/whisper-large-v3-mlx) и [Turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo) для MLX. В графическом интерфейсе для Whisper задан русский язык.

**Как сравнивать.** Запустите один и тот же фрагмент сначала на GigaAM, затем на Whisper. Очередь можно запустить повторно, программа создаст новую папку. Сверьте с записью фамилии, суммы, отрицания вроде «не согласовали» и последние слова перед паузами. Красивую пунктуацию проще исправить, чем потерянную фразу.

## Где хранятся модели

- **Windows из EXE** — `%LOCALAPPDATA%\Programs\CarpaccioTranscriber\models`
- **Mac из DMG** — `~/Library/Application Support/CarpaccioTranscriber/models`
- **Из исходников** — папка `models` рядом с `gui.py`.

На Windows вставьте путь в адресную строку Проводника, на Mac откройте Finder и нажмите **⇧⌘G**. Внутри `gigaam` лежат русская модель и её словарь. Whisper хранит файлы в кэше Hugging Face. Папка результатов выбирается отдельно в окне программы.

Если загрузка Whisper прервалась, проверьте свободное место и доступ к странице соответствующей модели, затем запустите тот же файл ещё раз. Для срочной задачи переключитесь на уже установленную GigaAM. Не удаляйте всю папку `models` во время обработки.

## Как добавить русскую Podlodka на Windows

Приложение ожидает [Podlodka](https://huggingface.co/bond005/whisper-large-v3-ru-podlodka) в формате **CTranslate2**. Ниже есть ссылки на пять готовых файлов. Конвертировать модель вручную не нужно.

1. Закройте приложение. Откройте [готовую конвертацию от bzikst на Hugging Face](https://huggingface.co/bzikst/faster-whisper-large-v3-ru-podlodka/tree/67aed7113802ce0b019774ed9d921eab4022d122). Это сторонний вариант модели, в установщик он не входит.
2. Скачайте все пять файлов по ссылкам ниже. Сохраните исходные имена, включая расширения.
3. Откройте [папку моделей Windows](#где-хранятся-модели). Создайте внутри неё папку `podlodka-ct2`. Переместите в неё все пять файлов без дополнительной вложенной папки.
4. Снова откройте приложение и выберите **«Whisper Large V3 · Русская Podlodka»**. Проверьте короткую запись. Если пункта нет, убедитесь, что путь заканчивается на `models\podlodka-ct2\model.bin`.

- [model.bin](https://huggingface.co/bzikst/faster-whisper-large-v3-ru-podlodka/resolve/67aed7113802ce0b019774ed9d921eab4022d122/model.bin?download=true) — веса, примерно 3,1 ГБ
- [config.json](https://huggingface.co/bzikst/faster-whisper-large-v3-ru-podlodka/resolve/67aed7113802ce0b019774ed9d921eab4022d122/config.json?download=true) — параметры модели
- [preprocessor_config.json](https://huggingface.co/bzikst/faster-whisper-large-v3-ru-podlodka/resolve/67aed7113802ce0b019774ed9d921eab4022d122/preprocessor_config.json?download=true) — подготовка звука
- [tokenizer.json](https://huggingface.co/bzikst/faster-whisper-large-v3-ru-podlodka/resolve/67aed7113802ce0b019774ed9d921eab4022d122/tokenizer.json?download=true) — преобразование текста в токены
- [vocabulary.json](https://huggingface.co/bzikst/faster-whisper-large-v3-ru-podlodka/resolve/67aed7113802ce0b019774ed9d921eab4022d122/vocabulary.json?download=true) — словарь

Этот способ рассчитан на Windows. У Mac с чипом Apple другой формат моделей Whisper. Дополнения WhisperX и NeMo требуют отдельной настройки окружения. Установка одного файла модели не добавляет разделение по говорящим.
