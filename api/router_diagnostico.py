import json
import logging
import os
import tempfile
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI

from diagnostico import (
    DiagnosticoRequest,
    LaboratorioResult,
    RadiografiResult,
    RADIO_EXTS,
    build_messages,
)
from archivos_subidos import TAMANO_MAXIMO_BYTES, leer_archivo
from ejecucion_bloqueante import inferir, leer_con_ocr, leer_sin_ocr
from laboratorio import IMAGE_EXTENSIONS, extraer_laboratorio
from lector_ocr import obtener_lector
from predictor import predictor
from service_security import require_ai_operation

router_diag = APIRouter(prefix='/ia', tags=['diagnostico'])
logger = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None
_MODEL              = os.getenv('OPENAI_MODEL', 'gpt-4o')
_MAX_TOKENS         = int(os.getenv('OPENAI_MAX_TOKENS', '4096'))
_MAX_CONTINUACIONES = 3

LAB_EXTS = {'.pdf'} | IMAGE_EXTENSIONS


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        api_key = os.getenv('OPENAI_API_KEY', '')
        if not api_key:
            raise RuntimeError('OPENAI_API_KEY no está configurada.')
        _client = AsyncOpenAI(api_key=api_key)
    return _client


def _extraer_laboratorio(ruta_archivo, especie, usa_ocr):
    reader = obtener_lector() if usa_ocr else None
    return extraer_laboratorio(ruta_archivo, especie=especie, reader=reader)


def _parse_lab(raw: dict) -> Optional[LaboratorioResult]:
    try:
        return LaboratorioResult.model_validate(raw)
    except Exception as exc:
        campos = exc.errors(include_input=False, include_url=False) if hasattr(exc, 'errors') else None
        logger.warning('Resultado de laboratorio descartado por formato invalido (%s): %s',
                       type(exc).__name__, campos)
        return None


def _combinar_predicciones(all_preds: List[dict]) -> RadiografiResult:
    """Toma el máximo de probabilidad por clase entre todas las radiografías."""
    combined: Dict[str, dict] = {}
    for pred in all_preds:
        for cls, data in pred.get('predictions', {}).items():
            if cls not in combined or data['probability'] > combined[cls]['probability']:
                combined[cls] = dict(data)
    diagnoses = [cls for cls, data in combined.items() if data.get('positive', False)]
    return RadiografiResult(diagnoses=diagnoses, predictions=combined)


async def _sse_stream(
    messages: list,
    escenario: str,
    image_quality: Optional[dict] = None,
    model_result: Optional[dict] = None,
) -> AsyncGenerator[str, None]:
    client = _get_client()

    meta: dict = {'type': 'meta', 'escenario': escenario, 'modelo': _MODEL}
    if image_quality and not image_quality.get('parece_radiografia', True):
        meta['image_quality'] = {
            'parece_radiografia': False,
            'issues': image_quality.get('issues', []),
        }
    yield f"data: {json.dumps(meta)}\n\n"
    if model_result:
        yield f"data: {json.dumps({'type': 'model_result', **model_result})}\n\n"

    current_messages = list(messages)
    continuaciones   = 0

    while True:
        stream = await client.chat.completions.create(
            model=_MODEL,
            messages=current_messages,
            max_tokens=_MAX_TOKENS,
            temperature=0.3,
            stream=True,
        )

        parte_texto  = ''
        finish_reason = None

        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            if choice:
                delta         = choice.delta.content or ''
                finish_reason = choice.finish_reason
                if delta:
                    parte_texto += delta
                    yield f"data: {json.dumps({'type': 'chunk', 'text': delta})}\n\n"

        if finish_reason == 'length' and continuaciones < _MAX_CONTINUACIONES:
            continuaciones += 1
            yield f"data: {json.dumps({'type': 'continuando', 'parte': continuaciones})}\n\n"
            current_messages = current_messages + [
                {'role': 'assistant', 'content': parte_texto},
                {'role': 'user', 'content': 'Continúa desde donde te quedaste, sin repetir lo ya escrito.'},
            ]
            continue

        break

    yield f"data: {json.dumps({'type': 'done'})}\n\n"


async def _diagnostico_stream(
    motivo_consulta: str,
    especie: str,
    nombre_paciente: Optional[str],
    edad: Optional[str],
    sexo: Optional[str],
    peso: Optional[str],
    radios: List[tuple[str, str, bytes]],
    labs: List[tuple[str, str, bytes]],
) -> AsyncGenerator[str, None]:
    """Procesa archivos después del primer evento para mantener viva la conexión."""
    yield f"data: {json.dumps({'type': 'status', 'stage': 'procesando_radiografias'})}\n\n"

    all_preds: List[dict] = []
    errores_radio: List[dict] = []
    for orden, (filename, ext, raw) in enumerate(radios, start=1):
        try:
            pred = await inferir(predictor.predict, raw, filename)
            pred['filename'] = filename
            all_preds.append(pred)
        except Exception:
            logger.exception('Radiografia %d de %d (%s) descartada: fallo la prediccion',
                             orden, len(radios), ext)
            errores_radio.append({'filename': filename, 'message': 'No se pudo procesar esta radiografía.'})

    radio_result: Optional[RadiografiResult] = None
    dicom_metadata: Optional[dict] = None
    image_quality: Optional[dict] = None
    model_result: Optional[dict] = None
    if radios:
        radio_result = _combinar_predicciones(all_preds) if all_preds else RadiografiResult()
        dicom_metadata = next((p['dicom_metadata'] for p in all_preds if p.get('dicom_metadata')), None)
        image_quality = next((p['image_quality'] for p in all_preds if p.get('image_quality')), None)
        model_result = {
            'model': 'densenet121',
            'radiographs': all_preds,
            'summary': radio_result.model_dump(),
            'errors': errores_radio,
        }

    yield f"data: {json.dumps({'type': 'status', 'stage': 'procesando_laboratorio'})}\n\n"
    lab_results: List[LaboratorioResult] = []
    for orden, (_filename, ext, raw) in enumerate(labs, start=1):
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            if ext in IMAGE_EXTENSIONS:
                resultado = await leer_con_ocr(_extraer_laboratorio, tmp_path, especie, True)
            else:
                resultado = await leer_sin_ocr(_extraer_laboratorio, tmp_path, especie, False)
            if 'error' in resultado:
                logger.warning('Hemograma %d de %d (%s) descartado: %s',
                               orden, len(labs), ext, resultado['error'])
            else:
                parsed = _parse_lab(resultado)
                if parsed:
                    lab_results.append(parsed)
        except Exception:
            logger.exception('Hemograma %d de %d (%s) descartado: fallo la extraccion',
                             orden, len(labs), ext)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    req = DiagnosticoRequest(
        motivo_consulta=motivo_consulta,
        especie=especie,
        nombre_paciente=nombre_paciente,
        edad=edad,
        sexo=sexo,
        peso=peso,
        n_radiografias=len(radios),
        radiografia=radio_result,
        laboratorio=lab_results if lab_results else None,
        dicom_metadata=dicom_metadata,
        image_quality=image_quality,
    )
    escenario, messages = build_messages(req)
    yield f"data: {json.dumps({'type': 'status', 'stage': 'redactando_informe'})}\n\n"
    async for event in _sse_stream(messages, escenario, image_quality, model_result):
        yield event


@router_diag.post('/diagnostico')
async def generar_diagnostico(
    motivo_consulta: str         = Form(..., min_length=10),
    especie: str                 = Form('Perro'),
    nombre_paciente: Optional[str] = Form(None),
    edad: Optional[str]          = Form(None),
    sexo: Optional[str]          = Form(None),
    peso: Optional[str]          = Form(None),
    archivo_radiografia: List[UploadFile] = File(default=[]),
    archivo_hemograma:   List[UploadFile] = File(default=[]),
    _claims: dict = Depends(require_ai_operation('diagnostico')),
):
    try:
        _get_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    radio_files = [f for f in archivo_radiografia if f and f.filename]
    lab_files   = [f for f in archivo_hemograma   if f and f.filename]

    # Leer los archivos es rápido; la inferencia y el OCR se realizan dentro del stream.
    presupuesto = TAMANO_MAXIMO_BYTES
    radios: List[tuple[str, str, bytes]] = []
    labs: List[tuple[str, str, bytes]] = []
    for f in radio_files:
        filename = f.filename or 'radiografia'
        ext = Path(filename).suffix.lower()
        if ext not in RADIO_EXTS:
            raise HTTPException(400, f'Formato de radiografía no soportado: "{ext}".')
        raw = await leer_archivo(f, presupuesto)
        presupuesto -= len(raw)
        if raw:
            radios.append((filename, ext, raw))

    for f in lab_files:
        filename = f.filename or 'laboratorio'
        ext = Path(filename).suffix.lower()
        if ext not in LAB_EXTS:
            raise HTTPException(400, f'Formato de hemograma no soportado: "{ext}".')
        raw = await leer_archivo(f, presupuesto)
        presupuesto -= len(raw)
        if raw:
            labs.append((filename, ext, raw))

    return StreamingResponse(
        _diagnostico_stream(
            motivo_consulta, especie, nombre_paciente, edad, sexo, peso, radios, labs
        ),
        media_type='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
        },
    )
