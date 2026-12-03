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


def _concordancia_proyecciones(all_preds: List[dict]) -> dict:
    """Resume coincidencia y variación por clase entre radiografías del mismo estudio."""
    total = len(all_preds)
    class_names = list(dict.fromkeys(
        cls
        for pred in all_preds
        for cls in pred.get('predictions', {})
        if cls != 'no_finding'
    ))
    classes = []
    for cls in class_names:
        observations = []
        for index, pred in enumerate(all_preds, start=1):
            data = pred.get('predictions', {}).get(cls)
            if not data:
                continue
            observations.append({
                'projection_index': index,
                'probability': float(data.get('probability', 0)),
                'threshold': float(data.get('threshold', 0.5)),
                'positive': bool(data.get('positive', False)),
            })
        if not observations:
            continue
        positives = sum(1 for item in observations if item['positive'])
        scores = [item['probability'] for item in observations]
        strongest = max(observations, key=lambda item: item['probability'])
        if total < 2:
            status = 'single_projection'
        elif positives == total and len(observations) == total:
            status = 'concordant'
        elif positives:
            status = 'partial'
        else:
            status = 'below_threshold'
        sample = next(
            pred['predictions'][cls]
            for pred in all_preds
            if cls in pred.get('predictions', {})
        )
        classes.append({
            'class_name': cls,
            'class_label': sample.get('label', cls),
            'status': status,
            'positive_count': positives,
            'evaluated_count': len(observations),
            'mean_probability': round(sum(scores) / len(scores), 4),
            'min_probability': round(min(scores), 4),
            'max_probability': round(max(scores), 4),
            'spread': round(max(scores) - min(scores), 4),
            'strongest_projection_index': strongest['projection_index'],
            'projections': observations,
        })
    classes.sort(
        key=lambda item: (item['positive_count'], item['mean_probability']),
        reverse=True,
    )
    if total < 2:
        overall = 'single_projection'
    elif any(item['status'] == 'concordant' and item['positive_count'] for item in classes):
        overall = 'concordant'
    elif any(item['status'] == 'partial' for item in classes):
        overall = 'partial'
    else:
        overall = 'no_positive_concordance'
    return {
        'total_radiographs': total,
        'overall_status': overall,
        'classes': classes,
    }


def _parse_contextos(raw: Optional[str]) -> dict[str, list[dict]]:
    if not raw:
        return {'archivo_radiografia': [], 'archivo_hemograma': []}
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError('Se esperaba una lista')
        result = {'archivo_radiografia': [], 'archivo_hemograma': []}
        for item in items:
            if not isinstance(item, dict):
                continue
            field = item.get('field')
            if field in result:
                result[field].append(item)
        return result
    except (TypeError, ValueError, json.JSONDecodeError):
        logger.warning('Se ignoró contexto de archivos con formato inválido')
        return {'archivo_radiografia': [], 'archivo_hemograma': []}


def _unpack_source(source: tuple) -> tuple[str, str, bytes, dict]:
    if len(source) >= 4:
        filename, ext, raw, context = source[:4]
        return filename, ext, raw, context or {}
    filename, ext, raw = source
    return filename, ext, raw, {}


async def _sse_stream(
    messages: list,
    escenario: str,
    image_quality: Optional[dict] = None,
) -> AsyncGenerator[str, None]:
    client = _get_client()

    meta: dict = {'type': 'meta', 'escenario': escenario, 'modelo': _MODEL}
    if image_quality and not image_quality.get('parece_radiografia', True):
        meta['image_quality'] = {
            'parece_radiografia': False,
            'issues': image_quality.get('issues', []),
        }
    yield f"data: {json.dumps(meta)}\n\n"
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
    radios: List[tuple],
    labs: List[tuple],
) -> AsyncGenerator[str, None]:
    """Procesa archivos después del primer evento para mantener viva la conexión."""
    yield f"data: {json.dumps({'type': 'status', 'stage': 'procesando_radiografias'})}\n\n"

    all_preds: List[dict] = []
    errores_radio: List[dict] = []
    for orden, source in enumerate(radios, start=1):
        filename, ext, raw, context = _unpack_source(source)
        try:
            pred = await inferir(predictor.predict, raw, filename)
            pred['filename'] = filename
            pred['source_context'] = context
            pred['analysis_id'] = f"{context.get('consulta_id', 'sin-consulta')}:{context.get('archivo_id', orden)}"
            all_preds.append(pred)
        except Exception:
            logger.exception('Radiografia %d de %d (%s) descartada: fallo la prediccion',
                             orden, len(radios), ext)
            errores_radio.append({
                'filename': filename,
                'source_context': context,
                'message': 'No se pudo procesar esta radiografía.',
            })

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
            'concordance': _concordancia_proyecciones(all_preds),
            'errors': errores_radio,
        }
        # La evidencia técnica no debe depender del OCR ni de OpenAI. Se envía
        # en cuanto terminan las radiografías para que permanezca visible aunque
        # una etapa posterior sea lenta o falle.
        yield f"data: {json.dumps({'type': 'model_result', **model_result})}\n\n"

    yield f"data: {json.dumps({'type': 'status', 'stage': 'procesando_laboratorio'})}\n\n"
    lab_results: List[LaboratorioResult] = []
    for orden, source in enumerate(labs, start=1):
        _filename, ext, raw, _context = _unpack_source(source)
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
                    parsed.filename = _filename
                    parsed.source_context = _context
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
        radiografias_detalle=[{
            'filename': pred.get('filename'),
            'source_context': pred.get('source_context'),
            'predictions': pred.get('predictions', {}),
            'diagnoses': pred.get('diagnoses', []),
        } for pred in all_preds],
        concordancia=_concordancia_proyecciones(all_preds),
        radiografias_imagenes=[{
            'filename': pred.get('filename') or 'radiografia',
            'data_url': pred.get('original_data_url'),
        } for pred in all_preds if pred.get('original_data_url')],
        laboratorio=lab_results if lab_results else None,
        dicom_metadata=dicom_metadata,
        image_quality=image_quality,
    )
    escenario, messages = build_messages(req)
    yield f"data: {json.dumps({'type': 'status', 'stage': 'redactando_informe'})}\n\n"
    async for event in _sse_stream(messages, escenario, image_quality):
        yield event


@router_diag.post('/diagnostico')
async def generar_diagnostico(
    motivo_consulta: str         = Form(..., min_length=10),
    especie: str                 = Form('Perro'),
    nombre_paciente: Optional[str] = Form(None),
    edad: Optional[str]          = Form(None),
    sexo: Optional[str]          = Form(None),
    peso: Optional[str]          = Form(None),
    contexto_archivos: Optional[str] = Form(None),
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
    contextos = _parse_contextos(contexto_archivos)
    radios: List[tuple[str, str, bytes, dict]] = []
    labs: List[tuple[str, str, bytes, dict]] = []
    for index, f in enumerate(radio_files):
        filename = f.filename or 'radiografia'
        ext = Path(filename).suffix.lower()
        if ext not in RADIO_EXTS:
            raise HTTPException(400, f'Formato de radiografía no soportado: "{ext}".')
        raw = await leer_archivo(f, presupuesto)
        presupuesto -= len(raw)
        if raw:
            context = contextos['archivo_radiografia'][index] if index < len(contextos['archivo_radiografia']) else {}
            radios.append((filename, ext, raw, context))

    for index, f in enumerate(lab_files):
        filename = f.filename or 'laboratorio'
        ext = Path(filename).suffix.lower()
        if ext not in LAB_EXTS:
            raise HTTPException(400, f'Formato de hemograma no soportado: "{ext}".')
        raw = await leer_archivo(f, presupuesto)
        presupuesto -= len(raw)
        if raw:
            context = contextos['archivo_hemograma'][index] if index < len(contextos['archivo_hemograma']) else {}
            labs.append((filename, ext, raw, context))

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
