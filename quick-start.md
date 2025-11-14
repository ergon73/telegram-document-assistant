# Быстрый старт

## Шаг 1: Клонирование репозитория

1. Клонируй репозиторий:
   ```bash
   git clone https://github.com/ergon73/telegram-document-assistant.git
   cd telegram-document-assistant
   ```

## Шаг 2: Настройка окружения

```bash
# Создай виртуальное окружение
python -m venv .venv

# Активируй его
source .venv/bin/activate  # Linux/Mac
# или
.venv\Scripts\activate  # Windows

# Установи зависимости
pip install -r requirements.txt
```

## Шаг 3: Настройка переменных окружения

1. Скопируй `.env.example` в `.env`:
   ```bash
   cp .env.example .env
   ```

2. Открой `.env` и заполни:
   ```dotenv
   BOT_TOKEN=получи_у_@BotFather
   OPENAI_API_KEY=sk-твой_ключ
   ```

## Шаг 4: Получение токенов

### Telegram Bot Token
1. Открой Telegram, найди [@BotFather](https://t.me/BotFather)
2. Отправь `/newbot`
3. Следуй инструкциям
4. Скопируй токен в `.env`

### OpenAI API Key
1. Зайди на [platform.openai.com](https://platform.openai.com)
2. API Keys → Create new secret key
3. Скопируй ключ в `.env`

## Шаг 5: Запуск

```bash
python bot_combined.py
```

Должно появиться: `Бот запущен!`

## Шаг 6: Тестирование

1. Найди своего бота в Telegram
2. Отправь `/start`
3. Отправь любой файл (PDF/DOCX/TXT/MD) для тестирования
4. Задай вопрос по содержимому документа
5. Затем: "Какой был мой прошлый вопрос?" (для проверки короткой памяти)

## Возможные проблемы

### Ошибка: `ModuleNotFoundError`
```bash
# Убедись, что виртуальное окружение активировано
pip install -r requirements.txt
```

### Ошибка: `Unsupported parameter: 'temperature'`
- Откройте `bot_combined.py`
- Найди вызов `client.chat.completions.create(...)`
- Убери параметры `temperature` и/или `max_tokens`

### Бот не отвечает
- Проверь, что токен правильный в `.env`
- Проверь, что бот запущен (видишь "Бот запущен!")
- Проверь логи в терминале

## Что дальше?

1. Прочитай [README.md](README.md) для подробностей о проекте
2. Протестируй все функции бота:
   - Короткую память (вопросы о предыдущих сообщениях)
   - Долгую память (вопросы по документам)
   - Мета-вопросы ("К каким документам у тебя есть доступ?")
   - Работу с несколькими документами
3. Загрузи свои документы и протестируй бота

Удачи! 🚀
