# Meeting Recall

Локальный архив аудио- и видеозаписей встреч. По готовому файлу строит расшифровку с тайм-кодами, разделяет реплики по спикерам и сохраняет кадры демонстрации экрана. Архив доступен из командной строки и через MCP.

## Установка

Распакуйте ZIP в постоянную папку, куда у вас есть доступ на запись. Откройте в ней терминал. Установщику нужны **uv** и **FFmpeg** (команды `ffmpeg` и `ffprobe`). Он создаст окружение Python 3.12 и скачает модели. Для первой установки нужны интернет и несколько гигабайт свободного места.

| Система | Зависимости | Установка Meeting Recall |
|---|---|---|
| macOS с Homebrew | `brew install uv ffmpeg` | `sh setup.sh` |
| Linux x86-64 (Ubuntu/Debian) | `sudo apt install ffmpeg`, затем установите uv по ссылке ниже | `sh setup.sh` |
| Windows 10/11 x64, PowerShell | `winget install --id astral-sh.uv -e`, затем `winget install --id Gyan.FFmpeg -e` | Откройте новый PowerShell в папке проекта и выполните `.\setup.cmd` |

Если в системе нет winget, установите uv и FFmpeg вручную и добавьте папки с исполняемыми файлами в PATH. [Установка uv](https://docs.astral.sh/uv/getting-started/installation/) · [Сборки FFmpeg](https://ffmpeg.org/download.html)

Для Windows также требуется Microsoft Visual C++ Redistributable x64. Если пакет ещё не установлен, установите его перед первым запуском. [Требования CTranslate2](https://opennmt.net/CTranslate2/installation.html)

На Mac с Apple Silicon распознавание использует MLX и GPU. На Linux и Windows используется faster-whisper на CPU с вычислениями INT8. Обе версии по умолчанию используют Whisper large-v3-turbo. Аудио, транскрипты и кадры обрабатываются локально. При обращении через MCP выбранный клиент получает результаты вызванных инструментов.

## Как пользоваться

После подключения агента по инструкции ниже попросите: «добавь запись ~/Desktop/созвон.mkv» или «разбери вчерашнюю встречу». Агент сам вызовет нужные инструменты:

| Инструмент | Что делает |
|---|---|
| `add_meeting` | добавить видео или аудио и запустить обработку в фоне |
| `list_meetings`, `meeting_status` | список встреч, прогресс и сводка |
| `get_transcript` | транскрипт целиком или фрагмент по времени и спикеру (частями) |
| `search_transcript` | поиск с учётом окончаний русских слов |
| `list_frames`, `get_frame`, `get_frames` | моменты смены экрана и сами кадры |
| `rename_speakers` | «Спикер 1» → «Анна» |
| `reprocess` | переобработать: например, с точным числом спикеров |
| `save_note`, `get_note` | сохранить резюме или итоги рядом со встречей |

## Командная строка

На macOS и Linux активируйте окружение командой `. .venv/bin/activate`. В Windows можно вызывать `.\.venv\Scripts\python.exe` вместо `python` в командах ниже. Выполняйте команды из папки проекта.

```text
python mr.py add "созвон.mp4" --title "Планирование" --speakers 3
python mr.py list
python mr.py status ID
python mr.py transcript ID
python mr.py process ID --from diarize
```

Команда `add` выводит ID встречи и запускает обработку в фоне. Подставьте этот ID в следующие команды. Для запуска с выводом прогресса в том же терминале добавьте `--wait`. Ход фоновой обработки и ошибки записываются в `meetings/ID/process.log`.

## Где что лежит

- `meetings/<id>/` — `meta.json`, `audio.wav`, `whisper.json` (слова с тайм-кодами), `diarization.json`, `transcript.json` и `transcript.md`, `frames/` (кадры смены экрана), `notes/`, `process.log`.
- Исходное видео не копируется: хранится путь к нему. Если файл переместить, кадры будут открываться только из сохранённых `frames/`.
- `models/` — модели диаризации. Whisper лежит в кеше HuggingFace (`~/.cache/huggingface`).

## Подключение к LLM-агенту

После установки выберите свой клиент. Если нужен только разбор одной встречи в ChatGPT, проще всего приложить готовую расшифровку.

### ChatGPT — разбор одной встречи

1. В папке Meeting Recall выполните `.venv/bin/python mr.py add "путь к записи.mp4" --wait` на macOS/Linux или `.\.venv\Scripts\python.exe mr.py add "путь к записи.mp4" --wait` в PowerShell. Подставьте путь к своему аудио- или видеофайлу.
2. Когда появится «готово», откройте `meetings/<ID встречи>/transcript.md`. ID выводится в начале обработки.
3. Прикрепите этот файл к чату или вставьте его текст. Попросите: «Собери решения и поручения. Для каждого укажи спикера и тайм-код. Если срок не назван, так и напиши». В ChatGPT попадёт переданная расшифровка.

### ChatGPT — работа со всем архивом через MCP

Для вызова инструментов из веб-чата нужен доступ к пользовательским MCP-плагинам в рабочем пространстве ChatGPT. Локальный сервер из ZIP можно подключить через OpenAI Secure MCP Tunnel. Доступные действия зависят от тарифа и прав пользователя. Через это подключение ChatGPT сможет получать запрошенные транскрипты и кадры, а при наличии прав на запись — добавлять встречи и сохранять заметки. [Доступ и права в ChatGPT](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt)

1. В настройках туннелей OpenAI Platform создайте туннель для нужного рабочего пространства. Понадобятся его `tunnel_id`, ключ для запуска клиента и разрешения на использование туннеля. Установите `tunnel-client` на компьютер с архивом по официальной инструкции. [Настройка Secure MCP Tunnel](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)
2. Выполните в папке проекта `.venv/bin/python mr.py mcp-config` на macOS/Linux или `.\.venv\Scripts\python.exe mr.py mcp-config` в PowerShell. В примере настройки туннеля из документации выберите профиль **stdio**. Для `--mcp-command` используйте абсолютный путь к Python из поля `command` и путь к `server.py` из `args`. Каждый путь с пробелами заключите в кавычки.
3. Запустите `tunnel-client doctor --profile local-stdio --explain`, затем `tunnel-client run --profile local-stdio`, если использовали имя профиля из примера. Оставьте клиент работающим, пока нужен доступ к архиву.
4. В ChatGPT откройте **Plugins → + → Add custom MCP server**, укажите имя `meeting-recall`, выберите **Tunnel** и свой туннель. Создайте плагин и проверьте, что среди обнаруженных инструментов есть `list_meetings`. В чате выберите плагин и попросите: «Покажи список встреч из Meeting Recall». [Подключение и проверка плагина](https://developers.openai.com/plugins/deploy/connect-chatgpt)

### Codex CLI

В терминале откройте папку установленного Meeting Recall и один раз зарегистрируйте сервер.

**macOS или Linux**

```sh
codex mcp add meeting-recall -- "$PWD/.venv/bin/python" "$PWD/server.py"
```

**Windows PowerShell**

```powershell
codex mcp add meeting-recall -- "$PWD\.venv\Scripts\python.exe" "$PWD\server.py"
```

Выполните `codex mcp list`, откройте новый чат Codex и попросите: «Вызови list_meetings в Meeting Recall». Ответ с пустым списком ожидаем при первой установке. [MCP в Codex](https://developers.openai.com/codex/mcp)

### Claude Desktop, VS Code с GitHub Copilot и другие локальные агенты

Получите параметры сервера командой `.venv/bin/python mr.py mcp-config` на macOS/Linux или `.\.venv\Scripts\python.exe mr.py mcp-config` в PowerShell.

- **Claude Desktop.** Откройте конфигурацию MCP через настройки разработчика. Если она пустая, вставьте выведенный JSON целиком. Если уже есть другие серверы, добавьте только запись `meeting-recall` внутрь `mcpServers`. Перезапустите клиент.
- **VS Code с GitHub Copilot.** Для локального агентского сеанса добавьте запись `meeting-recall` из вывода команды в раздел `mcpServers` файла `.mcp.json` в корне рабочей папки. В **Chat: Open Customizations → MCP Servers** проверьте, что сервер включён. [Конфигурация MCP для Copilot](https://code.visualstudio.com/docs/agents/reference/mcp-configuration)
- **Другой агент с поддержкой локального MCP.** Выберите тип подключения `stdio`. Имя сервера — `meeting-recall`, исполняемый файл — значение `command`, единственный аргумент — путь из `args`. Агент должен запускаться на компьютере, где доступны эти пути и сами записи.

**Первая проверка.** Попросите агента: «Вызови list_meetings». Затем: «Добавь встречу из файла …» с полным путём к записи. После обработки попросите: «Найди, где обсуждали сроки, и приведи реплики с тайм-кодами».

Если агент не видит сервер, проверьте сам Meeting Recall командой `.venv/bin/python smoke_mcp.py` или `.\.venv\Scripts\python.exe smoke_mcp.py`. Она запускает сервер с временным пустым архивом и выводит доступные инструменты.

## Настройки (поля в meta.json, затем `reprocess`)

- `num_speakers` — точное число говоривших. Разметка сначала идёт автоматически: на длинной записи она дробит людей на мелкие кластеры. Затем `num_speakers` крупнейших кластеров остаются спикерами, а остальные присоединяются к ближайшему по голосу. Без `num_speakers` спикерами остаются кластеры, у которых не меньше 20 секунд и 2% речи. Сырая разметка кешируется в `diarization_raw.json`, поэтому смена числа спикеров занимает секунды.
- `cluster_threshold` (0.5) — порог автоматической разметки: меньше значение → мельче кластеры.
- `scene_threshold` (0.08) — чувствительность к смене экрана; `frame_max_gap` (60 с) — кадр не реже чем раз в N секунд; `frame_min_gap` (4 с) — серии кадров при прокрутке схлопываются в последний.
- `vocabulary` — термины и имена для распознавания.

## Как поделиться

Передайте архив `meeting-recall.zip`. Чтобы собрать его заново из текущего кода, запустите `python make_release.py`. В ZIP входят исходники, установщики и эта инструкция. У получателя создаётся собственный архив встреч и скачиваются модели.

## Лицензия

Код Meeting Recall распространяется по [лицензии MIT](LICENSE). Для сторонних библиотек и моделей действуют их собственные лицензии.
