import threading

from fastapi.concurrency import run_in_threadpool

_cerrojo_inferencia = threading.Lock()
_cerrojo_ocr = threading.Lock()


def _con_cerrojo(cerrojo, funcion, args, kwargs):
    with cerrojo:
        return funcion(*args, **kwargs)


async def inferir(funcion, *args, **kwargs):
    return await run_in_threadpool(_con_cerrojo, _cerrojo_inferencia, funcion, args, kwargs)


async def leer_con_ocr(funcion, *args, **kwargs):
    return await run_in_threadpool(_con_cerrojo, _cerrojo_ocr, funcion, args, kwargs)


async def leer_sin_ocr(funcion, *args, **kwargs):
    return await run_in_threadpool(funcion, *args, **kwargs)
