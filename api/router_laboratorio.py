import tempfile
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from ejecucion_bloqueante import leer_con_ocr, leer_sin_ocr
from laboratorio import extraer_laboratorio, IMAGE_EXTENSIONS
from service_security import require_ai_operation

router_lab = APIRouter(prefix='/ia', tags=['laboratorio'])

ALLOWED_EXTENSIONS = {'.pdf'} | IMAGE_EXTENSIONS

_ocr_reader = None


def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        print('[laboratorio] Inicializando EasyOCR...')
        _ocr_reader = easyocr.Reader(['es', 'en'], gpu=False)
        print('[laboratorio] EasyOCR listo.')
    return _ocr_reader


def _extraer(ruta_archivo, especie, usa_ocr):
    reader = _get_ocr_reader() if usa_ocr else None
    return extraer_laboratorio(ruta_archivo, especie=especie, reader=reader)


@router_lab.post('/laboratorio')
async def analizar_laboratorio(
    archivo: UploadFile = File(...),
    especie: str = Form('Perro'),
    _claims: dict = Depends(require_ai_operation('laboratorio')),
):
    ext = Path(archivo.filename).suffix.lower() if archivo.filename else ''
    if not ext or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f'Formato no soportado: "{ext}". Acepta: PDF, JPG, PNG, BMP, TIFF.',
        )

    data = await archivo.read()
    if not data:
        raise HTTPException(status_code=400, detail='El archivo está vacío.')

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        if ext in IMAGE_EXTENSIONS:
            resultado = await leer_con_ocr(_extraer, tmp_path, especie, True)
        else:
            resultado = await leer_sin_ocr(_extraer, tmp_path, especie, False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if 'error' in resultado:
        codigo = 422 if resultado.get('tipo') in {'pdf_escaneado', 'voucher_imagen'} else 400
        raise HTTPException(status_code=codigo, detail=resultado['error'])

    return resultado
