import asyncio
import copy
import logging
import mimetypes
from pathlib import Path
import re
import sys
import uuid
from core.memory import memory_redis

import gradio as gr
from gradio.themes import Soft
from core.config import APP_TITLE, BASE_DIR
from core.access.access_control import generate_no_access_response
from core.retrieval.engine import get_engine
from app.ai_config import build_messages, check_topic, generate_answer_stream

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logger = logging.getLogger(__name__)
APP_CSS = Path(__file__).with_name('interface.css').read_text(encoding='utf-8')
IMAGE_TYPES = {'.png', '.jpg', '.jpeg', '.webp'}
EXAMPLES = ['Bagaimana cara memilah sampah rumah tangga?',
            'Bagaimana mengolah sisa makanan menjadi kompos?',
            'Carikan referensi tentang daur ulang plastik.']


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(item if isinstance(item, str) else item.get('text', '')
                         for item in content if isinstance(item, (str, dict))).strip()
    return ''


def message_images(content):
    paths = []
    for item in content if isinstance(content, list) else [content]:
        if isinstance(item, dict):
            data = item.get('file', item)
            path = data.get('path') if isinstance(data, dict) else None
        else:
            path = getattr(item, 'path', None)
        if path and Path(path).is_file() and Path(path).suffix.lower() in IMAGE_TYPES:
            paths.append(str(Path(path).resolve()))
    return list(dict.fromkeys(paths))


def resolve_image_path(payload, content=''):
    found = payload.get('filename') or payload.get('file_path') or payload.get('file_name')
    if not found:
        marker = re.search(r'\[IMG_DISPLAY:\s*([^\r\n]+?)\]', content)
        found = marker.group(1) if marker else None
    if not found:
        return None
    path = Path(found)
    root = (BASE_DIR / 'output_images').resolve()
    candidates = [path if path.is_absolute() else BASE_DIR / path,
                  root / payload.get('document_name', '') / path.name, root / path.name]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_relative_to(root) and resolved.is_file() and resolved.suffix.lower() in IMAGE_TYPES:
            return str(resolved)
    return None


def add_user_message(message, history):
    history = copy.deepcopy(history or [])
    text = (message.get('text') or '').strip() if isinstance(message, dict) else str(message or '').strip()
    files = (message.get('files') or []) if isinstance(message, dict) else []
    content = []
    for upload in files:
        path = (upload.get('path') or upload.get('name')) if isinstance(upload, dict) else getattr(upload, 'path', upload)
        if not path or not Path(path).is_file() or Path(path).suffix.lower() not in IMAGE_TYPES:
            raise gr.Error('Gunakan gambar PNG, JPG, JPEG, atau WEBP yang valid.')
        content.append({'type': 'file', 'file': {'path': str(Path(path).resolve()),
                        'mime_type': mimetypes.guess_type(str(path))[0]}})
    if text:
        content.append({'type': 'text', 'text': text})
    if content:
        history.append({'role': 'user', 'content': content})
    return history, gr.update(value={'text': '', 'files': []})


def _memory_module():
    return memory_redis


def _load_backend():
    return get_engine(), build_messages, generate_answer_stream


def clear_redis_memory(role, session_id):
    try:
        _memory_module().reset_memory(f'{role.lower()}_{session_id}')
    except Exception:
        logger.exception('Gagal menghapus memori Redis')
        gr.Warning('Riwayat lokal dibersihkan; memori Redis belum dapat dihapus.')
    return [], uuid.uuid4().hex, 'Percakapan baru siap.'


async def bot_response(history, role, session_id):
    if not history or history[-1].get('role') != 'user':
        return
    history = copy.deepcopy(history)
    query = message_text(history[-1]['content'])
    images = message_images(history[-1]['content'])
    past = [{'role': m['role'], 'content': message_text(m['content'])} for m in history[:-1]]
    history.append({'role': 'assistant', 'content': 'Sedang mencari referensi...'})
    yield history, 'Mempersiapkan pencarian...'
    if role.lower() == 'guest':
        history[-1]['content'] = generate_no_access_response(query or 'Jelaskan gambar ini', 'guest', set())
        yield history, 'Akses referensi dibatasi untuk Guest.'
        return
    user_key = f'{role.lower()}_{session_id}'
    try:
        if query:
            history[-1]['content'] = 'Sedang memeriksa topik pertanyaan...'
            yield history, 'Memeriksa topik pertanyaan...'
            topic = await asyncio.to_thread(check_topic, query, past)
            if topic == 'OUT_OF_SCOPE':
                history[-1]['content'] = (
                    'Saya hanya membantu pertanyaan tentang pengelolaan sampah dan limbah.'
                )
                yield history, 'Permintaan di luar cakupan.'
                return
            if topic == 'GREETING' and not images:
                history[-1]['content'] = (
                    'Halo! Ada yang ingin ditanyakan tentang sampah atau limbah?'
                )
                yield history, 'Siap membantu.'
                return
            history[-1]['content'] = 'Sedang mencari referensi...'
            yield history, 'Mempersiapkan pencarian...'
        engine, build_messages, generate_answer_stream = await asyncio.to_thread(_load_backend)
        context, metadata, completed = '', {}, False
        labels = {0: 'Referensi dipilih', 1: 'Pencarian selesai', 2: 'Referensi relevan disusun'}
        async for state in engine.pipeline(query, query_images=images, user_role=role.lower()):
            metadata.update(state.get('metadata', {}))
            if state['step'] == -1:
                completed = True
                context = state.get('context', '')
                if state.get('access_denied'):
                    history[-1]['content'] = context
                    yield history, 'Akses referensi dibatasi.'
                    return
            else:
                yield history, labels.get(state['step'], 'Mencari referensi...')
        if not completed:
            raise RuntimeError('Pipeline retrieval belum menghasilkan status akhir.')
        memories = []
        try:
            memory = _memory_module()
            if memory.get_Redis() is not None:
                vector = await engine.embed_text(query or 'gambar limbah')
                memories = await asyncio.to_thread(memory.search_memory, vector, user_key)
        except Exception:
            logger.exception('Memori tidak tersedia')
        history[-1]['content'] = 'Sedang menyiapkan jawaban...'
        yield history, 'Menyusun konteks jawaban...'
        messages = await asyncio.to_thread(build_messages, query, context, past, memories, images)
        answer = ''
        yield history, 'Menunggu model jawaban...'
        async for chunk in generate_answer_stream(messages):
            answer += chunk or ''
            history[-1]['content'] = re.sub(r'\[IMG_DISPLAY:.*?\]', '', answer).strip()
            yield history, 'Menyusun jawaban dari referensi...'
        if not answer.strip():
            raise RuntimeError('Model tidak menghasilkan jawaban.')
        output_images = []
        for doc in metadata.get('reranked_docs', []):
            path = resolve_image_path(doc.get('payload', {}))
            if path and path not in output_images:
                output_images.append(path)
        clean = re.sub(r'\[IMG_DISPLAY:.*?\]', '', answer).strip()
        history[-1]['content'] = [{'type': 'text', 'text': clean}] + [
            {'type': 'file', 'file': {'path': p, 'mime_type': mimetypes.guess_type(p)[0]}}
            for p in output_images[:3]]
        yield history, 'Jawaban selesai.' if context else 'Jawaban selesai · Referensi tidak ditemukan dalam basis pengetahuan.'
        try:
            memory = _memory_module()
            if memory.get_Redis() is not None:
                vector = await engine.embed_text(f'Q: {query}\nA: {answer[:400]}')
                await asyncio.to_thread(memory.save_memory, user_key, query or 'Gambar limbah', answer[:400], vector)
        except Exception:
            logger.exception('Penyimpanan memori gagal')
    except Exception:
        logger.exception('Pipeline KelolaLimbah gagal')
        history[-1]['content'] = ('Pertanyaan belum dapat diproses. Pastikan model AI, indeks koleksi, dan data Qdrant '
                                 'sudah disiapkan.')
        yield history, 'Pemrosesan gagal · Lihat terminal untuk detail.'


def build_demo():
    with gr.Blocks(title=APP_TITLE) as demo:
        session = gr.State(value=lambda: uuid.uuid4().hex)
        with gr.Column(elem_id='kelola-app'):
            gr.HTML("<header class='app-header'><span class='brand-icon' aria-hidden='true'>♻</span>"
                    "<div><p class='eyebrow'>ASISTEN PENGELOLAAN LIMBAH</p><h1>AI KelolaLimbah</h1>"
                    "<p>Kenali sampahnya. Temukan cara mengelolanya.</p></div></header>")
            with gr.Row(elem_id='workspace'):
                with gr.Column(scale=1, min_width=240, elem_id='sidebar'):
                    gr.Markdown('### Mulai dari pertanyaan Anda\nPanduan pemilahan, daur ulang, kompos, serta pencarian laporan dan regulasi.')
                    role = gr.Radio(['Admin', 'User', 'Guest'], value='User', label='Peran akses (demo)')
                    gr.Markdown('Guest tidak dapat membuka referensi. Pilihan peran ini untuk pengujian lokal; belum merupakan login.')
                    clear = gr.Button('Percakapan baru', variant='secondary')
                    gr.Markdown('**Referensi multimodal**\n\nTelusuri dokumen, gambar, dan frame video yang sudah dimasukkan ke basis pengetahuan.')
                with gr.Column(scale=3, min_width=300, elem_id='chat-panel'):
                    chatbot = gr.Chatbot(label='Percakapan KelolaLimbah', show_label=False, height=460, elem_id='chatbot',
                                         placeholder='Tanyakan cara mengelola sampah dan limbah, atau lampirkan gambar.')
                    status = gr.Markdown('Siap menerima pertanyaan.', elem_id='chat-status')
                    chat_input = gr.MultimodalTextbox(placeholder='Tanyakan tentang sampah, kompos, atau daur ulang...',
                        label='Pertanyaan dan gambar', sources=['upload'], file_types=sorted(IMAGE_TYPES),
                        file_count='multiple', lines=2, elem_id='chat-input', max_plain_text_length=6000)
                    gr.Examples([[q] for q in EXAMPLES], inputs=[chat_input], label='Contoh pertanyaan')
                    stop = gr.Button('Hentikan jawaban', variant='secondary')
            gr.Markdown('Jawaban AI perlu diperiksa bersama sumbernya. Deskripsi gambar merupakan perkiraan.', elem_id='app-footer')
        submitted = chat_input.submit(add_user_message, [chat_input, chatbot], [chatbot, chat_input], queue=False)
        generated = submitted.then(bot_response, [chatbot, role, session], [chatbot, status], concurrency_limit=1)
        stop.click(lambda: 'Jawaban dihentikan.', outputs=[status], cancels=[generated], queue=False)
        clear.click(clear_redis_memory, [role, session], [chatbot, session, status], cancels=[generated])
        role.change(clear_redis_memory, [role, session], [chatbot, session, status], cancels=[generated])
    return demo.queue(default_concurrency_limit=1)


demo = build_demo()

if __name__ == '__main__':
    demo.launch(css=APP_CSS, theme=Soft(primary_hue='emerald'),
                allowed_paths=[str(BASE_DIR / 'output_images')],
                blocked_paths=[str(BASE_DIR / '.env'), str(BASE_DIR / '.git')], max_file_size='10mb', share=False)
