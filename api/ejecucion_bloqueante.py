import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from fastapi.concurrency import run_in_threadpool

_ejecutor_ia = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ia')


async def _en_el_hilo_de_ia(funcion, args, kwargs):
    bucle = asyncio.get_running_loop()
    return await bucle.run_in_executor(_ejecutor_ia, functools.partial(funcion, *args, **kwargs))


async def inferir(funcion, *args, **kwargs):
    return await _en_el_hilo_de_ia(funcion, args, kwargs)


async def leer_con_ocr(funcion, *args, **kwargs):
    return await _en_el_hilo_de_ia(funcion, args, kwargs)


async def leer_sin_ocr(funcion, *args, **kwargs):
    return await run_in_threadpool(funcion, *args, **kwargs)
