"""
Telegram-бот с комбинированной памятью:
- Короткая память: последние N сообщений в оперативной памяти
- Долгая память: векторная БД ChromaDB для документов (RAG)
"""

import os
import logging
import uuid
from collections import defaultdict, deque
from typing import Dict, Deque, List, Optional, TypedDict
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message
from aiogram.enums import ParseMode
from aiogram.client.default import DefaultBotProperties
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from docx import Document
import aiohttp
import aiofiles

# Загрузка переменных окружения
load_dotenv()

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Константы и настройки
BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
SHORT_MEMORY_SIZE = int(os.getenv("SHORT_MEMORY_SIZE", "10"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

PERSIST_DIR = "./memory"
UPLOADS_DIR = "./uploads"

# Создание директорий
Path(PERSIST_DIR).mkdir(exist_ok=True)
Path(UPLOADS_DIR).mkdir(exist_ok=True)

# Инициализация клиентов
bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
dp = Dispatcher()
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Типы данных
class ChatMessage(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str

# Короткая память: словарь user_id -> deque сообщений
short_memory: Dict[int, Deque[ChatMessage]] = defaultdict(
    lambda: deque(maxlen=SHORT_MEMORY_SIZE)
)


def chunk_text(text: str) -> List[str]:
    """
    Разбивает текст на пересекающиеся чанки.
    
    Args:
        text: Исходный текст
        
    Returns:
        Список чанков
    """
    if not text or len(text.strip()) == 0:
        return []
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        
        # Если не последний чанк, пытаемся закончить на границе слова
        if end < text_length:
            # Ищем последний пробел или перенос строки в пределах overlap
            last_space = chunk.rfind(' ', start, end)
            last_newline = chunk.rfind('\n', start, end)
            break_point = max(last_space, last_newline)
            
            if break_point > start + CHUNK_SIZE - CHUNK_OVERLAP:
                chunk = chunk[:break_point + 1]
                end = start + len(chunk)
        
        chunks.append(chunk.strip())
        
        # Переход к следующему чанку с учетом overlap
        start = end - CHUNK_OVERLAP
        if start >= text_length:
            break
    
    return [chunk for chunk in chunks if chunk]  # Убираем пустые чанки


def load_document(path: str) -> List[str]:
    """
    Извлекает текст из документа и разбивает на чанки.
    Поддерживает: .pdf, .docx/.doc, .txt, .md
    
    Args:
        path: Путь к файлу
        
    Returns:
        Список чанков текста
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    text = ""
    
    try:
        if suffix == '.pdf':
            reader = PdfReader(path)
            text = "\n".join([page.extract_text() for page in reader.pages])
            
        elif suffix in ['.docx', '.doc']:
            doc = Document(path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            
        elif suffix in ['.txt', '.md']:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            logger.warning(f"Неподдерживаемый формат файла: {suffix}")
            return []
            
    except Exception as e:
        logger.error(f"Ошибка при чтении файла {path}: {e}")
        return []
    
    if not text or len(text.strip()) == 0:
        logger.warning(f"Файл {path} пуст или не содержит текста")
        return []
    
    chunks = chunk_text(text)
    logger.info(f"Извлечено {len(chunks)} чанков из {path}")
    return chunks


def get_chroma_collection():
    """
    Получает или создает коллекцию ChromaDB для долгой памяти.
    
    Returns:
        Коллекция ChromaDB
    """
    client = chromadb.PersistentClient(path=PERSIST_DIR, settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name="long_memory",
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Получает эмбеддинги для списка текстов через OpenAI API.
    
    Args:
        texts: Список текстов для эмбеддинга
        
    Returns:
        Список векторов эмбеддингов
    """
    try:
        response = openai_client.embeddings.create(
            model=EMBED_MODEL,
            input=texts
        )
        return [item.embedding for item in response.data]
    except Exception as e:
        logger.error(f"Ошибка при получении эмбеддингов: {e}")
        return []


def embed_chunks(user_id: int, doc_id: str, chunks: List[str]) -> int:
    """
    Сохраняет чанки в ChromaDB с эмбеддингами.
    
    Args:
        user_id: ID пользователя Telegram
        doc_id: Уникальный ID документа
        chunks: Список текстовых чанков
        
    Returns:
        Количество сохраненных чанков
    """
    if not chunks:
        return 0
    
    collection = get_chroma_collection()
    
    # Получаем эмбеддинги
    embeddings = embed_texts(chunks)
    if not embeddings:
        logger.error("Не удалось получить эмбеддинги")
        return 0
    
    # Формируем данные для сохранения
    ids = [f"{user_id}_{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "user_id": str(user_id),
            "doc_id": doc_id,
            "chunk_index": str(i)
        }
        for i in range(len(chunks))
    ]
    
    try:
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=chunks
        )
        logger.info(f"Сохранено {len(chunks)} чанков для пользователя {user_id}, документ {doc_id}")
        return len(chunks)
    except Exception as e:
        logger.error(f"Ошибка при сохранении в ChromaDB: {e}")
        return 0


def retrieve_context(user_id: int, question: str, top_k: int = 5, doc_id: Optional[str] = None) -> List[str]:
    """
    Ищет релевантные фрагменты в долгой памяти (ChromaDB).
    
    Args:
        user_id: ID пользователя Telegram
        question: Вопрос пользователя
        top_k: Количество возвращаемых фрагментов
        doc_id: Опциональный фильтр по ID документа
        
    Returns:
        Список релевантных текстовых фрагментов
    """
    collection = get_chroma_collection()
    
    # Получаем эмбеддинг вопроса
    question_embeddings = embed_texts([question])
    if not question_embeddings:
        return []
    
    # Формируем фильтр по user_id
    where_filter = {"user_id": str(user_id)}
    if doc_id:
        where_filter["doc_id"] = doc_id
    
    try:
        results = collection.query(
            query_embeddings=question_embeddings,
            n_results=top_k,
            where=where_filter
        )
        
        if results['documents'] and len(results['documents']) > 0:
            return results['documents'][0]  # Возвращаем первый список документов
        return []
    except Exception as e:
        logger.error(f"Ошибка при поиске в ChromaDB: {e}")
        return []


def get_user_documents(user_id: int) -> Dict[str, int]:
    """
    Получает список документов пользователя и количество чанков в каждом.
    
    Args:
        user_id: ID пользователя Telegram
        
    Returns:
        Словарь {doc_id: количество_чанков}
    """
    collection = get_chroma_collection()
    
    try:
        # Получаем все записи пользователя
        results = collection.get(
            where={"user_id": str(user_id)}
        )
        
        if not results or not results.get('metadatas'):
            return {}
        
        # Подсчитываем чанки по документам
        doc_counts: Dict[str, int] = {}
        for metadata in results['metadatas']:
            doc_id = metadata.get('doc_id', '')
            if doc_id:
                doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
        
        return doc_counts
    except Exception as e:
        logger.error(f"Ошибка при получении списка документов: {e}")
        return {}


def is_meta_question(question: str) -> bool:
    """
    Определяет, является ли вопрос мета-вопросом о системе/памяти.
    
    Args:
        question: Текст вопроса
        
    Returns:
        True, если это мета-вопрос
    """
    question_lower = question.lower()
    
    # Точные фразы для мета-вопросов о системе
    meta_phrases = [
        "какие документы",
        "какие файлы",
        "что в памяти",
        "какая информация в памяти",
        "к каким документам",
        "к каким файлам",
        "какие данные",
        "что загружено",
        "что проиндексировано",
        "что содержится в памяти",
        "какая информация содержится"
    ]
    
    # Проверяем точные фразы
    if any(phrase in question_lower for phrase in meta_phrases):
        return True
    
    # Проверяем "что ты знаешь" только если нет конкретной темы после
    if "что ты знаешь" in question_lower:
        # Если после "что ты знаешь" идет конкретная тема (о Греции, об Одиссее и т.д.), 
        # это не мета-вопрос, а вопрос по содержимому
        if " о " in question_lower or " об " in question_lower:
            # Проверяем, есть ли конкретная тема
            parts = question_lower.split("что ты знаешь")
            if len(parts) > 1:
                after_phrase = parts[1].strip()
                # Если есть конкретная тема (не пусто и не только про систему), это не мета-вопрос
                if after_phrase and len(after_phrase) > 3:
                    return False
        return True
    
    return False


def format_meta_answer(user_id: int, question: str) -> Optional[str]:
    """
    Формирует ответ на мета-вопросы о системе.
    
    Args:
        user_id: ID пользователя Telegram
        question: Текст вопроса
        
    Returns:
        Ответ на мета-вопрос или None, если это не мета-вопрос
    """
    if not is_meta_question(question):
        return None
    
    question_lower = question.lower()
    documents = get_user_documents(user_id)
    
    if not documents:
        return (
            "📚 У меня пока нет загруженных документов в памяти.\n\n"
            "Отправьте мне файл (PDF, DOCX, TXT или MD), и я проиндексирую его содержимое."
        )
    
    # Формируем информацию о документах
    total_chunks = sum(documents.values())
    doc_count = len(documents)
    
    answer_parts = []
    
    if "документ" in question_lower or "файл" in question_lower:
        answer_parts.append(
            f"📚 У меня есть доступ к {doc_count} документу(ам) в памяти:\n"
            f"• Всего проиндексировано чанков: {total_chunks}\n"
            f"• Количество документов: {doc_count}"
        )
        
        # Пытаемся получить примеры содержимого для описания документов
        collection = get_chroma_collection()
        try:
            results = collection.get(where={"user_id": str(user_id)}, limit=10)
            if results and results.get('documents'):
                # Группируем по документам
                doc_samples: Dict[str, List[str]] = {}
                if results.get('metadatas'):
                    for i, metadata in enumerate(results['metadatas']):
                        doc_id = metadata.get('doc_id', '')
                        if doc_id and i < len(results['documents']):
                            if doc_id not in doc_samples:
                                doc_samples[doc_id] = []
                            doc_samples[doc_id].append(results['documents'][i][:200])  # Первые 200 символов
                
                if doc_samples:
                    answer_parts.append("\n📄 Примеры содержимого:")
                    for doc_id, samples in list(doc_samples.items())[:3]:  # Показываем до 3 документов
                        sample_text = samples[0][:150] + "..." if len(samples[0]) > 150 else samples[0]
                        answer_parts.append(f"• Документ {doc_id[:8]}...: {sample_text}")
        except Exception as e:
            logger.warning(f"Не удалось получить примеры содержимого: {e}")
    
    elif "информация" in question_lower or ("знаешь" in question_lower and not (" о " in question_lower or " об " in question_lower)) or "данные" in question_lower:
        answer_parts.append(
            f"📚 В моей памяти содержится информация из {doc_count} документов:\n"
            f"• Всего проиндексировано фрагментов: {total_chunks}\n\n"
            f"Я могу отвечать на вопросы по содержимому этих документов. "
            f"Задайте конкретный вопрос, и я найду релевантную информацию."
        )
        
        # Пытаемся получить примеры тем из документов
        collection = get_chroma_collection()
        try:
            results = collection.get(where={"user_id": str(user_id)}, limit=5)
            if results and results.get('documents'):
                answer_parts.append("\n💡 Примеры тем, о которых я могу рассказать:")
                for i, doc_text in enumerate(results['documents'][:3], 1):
                    # Берем первые слова как пример темы
                    preview = doc_text[:100].strip()
                    if preview:
                        answer_parts.append(f"• {preview}...")
        except Exception as e:
            logger.warning(f"Не удалось получить примеры тем: {e}")
    
    return "\n".join(answer_parts) if answer_parts else None


async def answer_with_memory(user_id: int, user_text: str, rag_top_k: int = 5) -> str:
    """
    Формирует ответ, объединяя долгую память (RAG) и короткую память.
    
    Args:
        user_id: ID пользователя Telegram
        user_text: Текст вопроса пользователя
        rag_top_k: Количество релевантных фрагментов для RAG
        
    Returns:
        Ответ бота
    """
    # Проверяем, является ли вопрос мета-вопросом о системе
    meta_answer = format_meta_answer(user_id, user_text)
    if meta_answer:
        return meta_answer
    
    # Получаем контекст из долгой памяти
    context_chunks = retrieve_context(user_id, user_text, top_k=rag_top_k)
    
    # Формируем системный промпт
    system_prompt = (
        "Ты — помощник. Если есть контекст документа — отвечай прежде всего на его основе. "
        "Если контекста недостаточно — используй историю диалога. "
        "**Не выдумывай факты о документе**. Если в контексте нет ответа на вопрос, "
        "честно скажи: 'Не нашёл ответа в документе.'"
    )
    
    # Собираем сообщения
    messages: List[ChatMessage] = [
        {"role": "system", "content": system_prompt}
    ]
    
    # Добавляем короткую память
    if user_id in short_memory:
        messages.extend(list(short_memory[user_id]))
    
    # Формируем сообщение пользователя с контекстом
    user_message_content = user_text
    if context_chunks:
        context_text = "\n\n".join(context_chunks)
        user_message_content = f"Контекст из документа:\n{context_text}\n\nВопрос: {user_text}"
    
    messages.append({"role": "user", "content": user_message_content})
    
    # Вызываем OpenAI API
    try:
        response = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=700
        )
        answer = response.choices[0].message.content
        return answer if answer else "Не удалось получить ответ от модели."
        
    except Exception as e:
        # Если ошибка из-за неподдерживаемых параметров, пробуем без них
        logger.warning(f"Ошибка с параметрами, пробуем без max_tokens: {e}")
        try:
            response = openai_client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages
            )
            answer = response.choices[0].message.content
            return answer if answer else "Не удалось получить ответ от модели."
        except Exception as e2:
            logger.error(f"Ошибка при обращении к OpenAI API: {e2}")
            return "Не удалось получить ответ от модели. Попробуйте позже."


@dp.message(Command("start"))
async def cmd_start(message: Message):
    """Обработчик команды /start"""
    welcome_text = (
        "👋 Привет! Я бот с комбинированной памятью.\n\n"
        "📚 <b>Что я умею:</b>\n"
        "• Запоминаю последние сообщения диалога (короткая память)\n"
        "• Индексирую загруженные документы (PDF, DOCX, TXT, MD)\n"
        "• Отвечаю на вопросы на основе документов (долгая память)\n"
        "• Объединяю контекст документа и историю диалога\n\n"
        "📄 <b>Как использовать:</b>\n"
        "1. Отправь мне документ (PDF/DOCX/TXT/MD)\n"
        "2. Задавай вопросы по содержимому\n"
        "3. Я буду помнить предыдущие сообщения\n\n"
        "Попробуй отправить файл или задать вопрос!"
    )
    await message.answer(welcome_text)


@dp.message(F.document)
async def handle_document(message: Message):
    """Обработчик загрузки документов"""
    user_id = message.from_user.id
    
    if not message.document:
        await message.answer("❌ Не удалось получить информацию о файле.")
        return
    
    file_name = message.document.file_name or "unknown"
    file_suffix = Path(file_name).suffix.lower()
    
    # Проверяем поддерживаемый формат
    supported_formats = ['.pdf', '.docx', '.doc', '.txt', '.md']
    if file_suffix not in supported_formats:
        await message.answer(
            f"❌ Неподдерживаемый формат файла: {file_suffix}\n"
            f"Поддерживаемые форматы: {', '.join(supported_formats)}"
        )
        return
    
    try:
        # Скачиваем файл
        file_info = await bot.get_file(message.document.file_id)
        user_uploads_dir = Path(UPLOADS_DIR) / str(user_id)
        user_uploads_dir.mkdir(parents=True, exist_ok=True)
        
        local_path = user_uploads_dir / file_name
        
        async with aiohttp.ClientSession() as session:
            async with session.get(f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_info.file_path}") as resp:
                if resp.status == 200:
                    async with aiofiles.open(local_path, 'wb') as f:
                        await f.write(await resp.read())
                else:
                    raise Exception(f"Ошибка скачивания файла: статус {resp.status}")
        
        # Извлекаем текст и разбиваем на чанки
        chunks = load_document(str(local_path))
        
        if not chunks:
            await message.answer("❌ Не удалось извлечь текст из документа. Возможно, файл пуст или повреждён.")
            return
        
        # Генерируем уникальный ID документа
        doc_id = str(uuid.uuid4())
        
        # Сохраняем в ChromaDB
        chunks_count = embed_chunks(user_id, doc_id, chunks)
        
        if chunks_count > 0:
            await message.answer(
                f"✅ Документ проиндексирован!\n"
                f"📊 Чанков: {chunks_count}\n"
                f"Теперь можешь задавать вопросы по содержимому."
            )
        else:
            await message.answer("❌ Не удалось проиндексировать документ.")
            
    except Exception as e:
        logger.error(f"Ошибка при обработке документа: {e}", exc_info=True)
        await message.answer("❌ Не удалось обработать документ. Попробуйте позже.")


@dp.message(F.text & ~F.via_bot)
async def handle_text(message: Message):
    """Обработчик текстовых сообщений"""
    user_id = message.from_user.id
    user_text = message.text or ""
    
    if not user_text.strip():
        return
    
    # Добавляем сообщение пользователя в короткую память
    short_memory[user_id].append({"role": "user", "content": user_text})
    
    try:
        # Получаем ответ с использованием памяти
        answer = await answer_with_memory(user_id, user_text)
        
        # Отправляем ответ
        await message.answer(answer)
        
        # Сохраняем ответ ассистента в короткую память
        short_memory[user_id].append({"role": "assistant", "content": answer})
        
    except Exception as e:
        logger.error(f"Ошибка при обработке текстового сообщения: {e}", exc_info=True)
        await message.answer("❌ Произошла ошибка при обработке сообщения. Попробуйте позже.")


async def main():
    """Главная функция запуска бота"""
    logger.info("Запуск бота...")
    
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN не установлен!")
        return
    
    if not OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY не установлен!")
        return
    
    logger.info("Бот запущен!")
    await dp.start_polling(bot)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())

