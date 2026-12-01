import os

from fastapi import HTTPException

MEGABYTE = 1024 * 1024
TAMANO_MAXIMO_BYTES = int(os.getenv('AI_MAX_UPLOAD_MB', '21')) * MEGABYTE


def _rechazar(maximo):
    raise HTTPException(
        status_code=413,
        detail=f'El archivo supera el tamaño máximo permitido de {maximo // MEGABYTE} MB.',
    )


async def leer_archivo(archivo, maximo=None):
    limite = TAMANO_MAXIMO_BYTES if maximo is None else maximo
    tamano = getattr(archivo, 'size', None)
    if tamano is not None and tamano > limite:
        _rechazar(limite)

    datos = bytearray()
    while True:
        trozo = await archivo.read(MEGABYTE)
        if not trozo:
            break
        datos.extend(trozo)
        if len(datos) > limite:
            _rechazar(limite)
    return bytes(datos)
