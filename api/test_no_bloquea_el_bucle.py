import asyncio
import threading
import time
import unittest
from unittest import mock

import router
import router_diagnostico
import router_laboratorio
from archivo_falso import ArchivoFalso
from ejecucion_bloqueante import inferir, leer_con_ocr, leer_sin_ocr
from predictor import predictor

DURACION_TRABAJO = 0.4
PAUSA_MAXIMA = 0.15


async def stream_sin_llm(*_args, **_kwargs):
    yield 'data: {"type":"done"}\n\n'


async def diagnostico_completo():
    respuesta = await router_diagnostico.generar_diagnostico(
        motivo_consulta='tos persistente desde hace una semana', especie='Perro', nombre_paciente=None,
        edad=None, sexo=None, peso=None,
        archivo_radiografia=[ArchivoFalso('radio.png')], archivo_hemograma=[ArchivoFalso('hemo.png')],
        _claims={})
    return [trozo async for trozo in respuesta.body_iterator]


async def medir_pausas_del_bucle(trabajo):
    pausas = []
    ultimo_latido = [time.perf_counter()]
    detener = asyncio.Event()

    async def latido():
        while not detener.is_set():
            await asyncio.sleep(0.01)
            ahora = time.perf_counter()
            pausas.append(ahora - ultimo_latido[0])
            ultimo_latido[0] = ahora

    tarea = asyncio.create_task(latido())
    try:
        resultado = await trabajo()
    finally:
        pausas.append(time.perf_counter() - ultimo_latido[0])
        detener.set()
        await tarea
    return resultado, max(pausas)


def trabajo_bloqueante(*_args, **_kwargs):
    time.sleep(DURACION_TRABAJO)
    return {'ok': True}


class EjecucionBloqueanteTest(unittest.IsolatedAsyncioTestCase):

    async def test_inferir_no_bloquea_el_bucle(self):
        resultado, pausa = await medir_pausas_del_bucle(lambda: inferir(trabajo_bloqueante))

        self.assertEqual({'ok': True}, resultado)
        self.assertLess(pausa, PAUSA_MAXIMA)

    async def test_leer_con_ocr_no_bloquea_el_bucle(self):
        resultado, pausa = await medir_pausas_del_bucle(lambda: leer_con_ocr(trabajo_bloqueante))

        self.assertEqual({'ok': True}, resultado)
        self.assertLess(pausa, PAUSA_MAXIMA)

    async def test_las_inferencias_no_se_solapan(self):
        en_curso = []
        maximo = []
        cerrojo = threading.Lock()

        def inferencia(*_args):
            with cerrojo:
                en_curso.append(1)
                maximo.append(len(en_curso))
            time.sleep(0.05)
            with cerrojo:
                en_curso.pop()
            return True

        await asyncio.gather(*[inferir(inferencia) for _ in range(5)])

        self.assertEqual(1, max(maximo))

    async def test_toda_la_inferencia_y_el_ocr_corren_siempre_en_el_mismo_hilo(self):
        hilos = []

        def anotar(*_args):
            hilos.append(threading.get_ident())
            return True

        await inferir(anotar)
        await leer_con_ocr(anotar)
        await asyncio.gather(*[inferir(anotar) for _ in range(6)])

        self.assertEqual(1, len(set(hilos)))
        self.assertNotEqual(threading.get_ident(), hilos[0])

    async def test_el_trabajo_sin_ocr_no_espera_al_hilo_de_ia(self):
        ocupado = threading.Event()
        liberar = threading.Event()

        def trabajo_largo(*_args):
            ocupado.set()
            liberar.wait(5)
            return True

        tarea = asyncio.create_task(inferir(trabajo_largo))
        while not ocupado.is_set():
            await asyncio.sleep(0.01)
        resultado = await asyncio.wait_for(leer_sin_ocr(lambda: 'pdf'), timeout=1)
        liberar.set()
        await tarea

        self.assertEqual('pdf', resultado)

    async def test_los_argumentos_llegan_a_la_funcion(self):
        resultado = await inferir(lambda a, b, c=0: (a, b, c), 1, 2, c=3)

        self.assertEqual((1, 2, 3), resultado)

    async def test_una_excepcion_de_la_funcion_se_propaga(self):
        def falla():
            raise ValueError('fallo de prueba')

        with self.assertRaises(ValueError):
            await inferir(falla)


class EndpointsNoBloqueanTest(unittest.IsolatedAsyncioTestCase):

    async def test_radiografia_no_bloquea_el_bucle(self):
        with mock.patch.object(predictor, 'predict', side_effect=trabajo_bloqueante):
            resultado, pausa = await medir_pausas_del_bucle(
                lambda: router.predict_radiografia(file=ArchivoFalso('radio.png'), _claims={}))

        self.assertEqual({'ok': True}, resultado)
        self.assertLess(pausa, PAUSA_MAXIMA)

    async def test_laboratorio_con_imagen_no_bloquea_el_bucle(self):
        with mock.patch.object(router_laboratorio, 'obtener_lector', return_value=object()), \
                mock.patch.object(router_laboratorio, 'extraer_laboratorio', side_effect=trabajo_bloqueante):
            resultado, pausa = await medir_pausas_del_bucle(
                lambda: router_laboratorio.analizar_laboratorio(
                    archivo=ArchivoFalso('hemo.png'), especie='Perro', _claims={}))

        self.assertEqual({'ok': True}, resultado)
        self.assertLess(pausa, PAUSA_MAXIMA)

    async def test_laboratorio_con_pdf_no_bloquea_el_bucle_ni_usa_ocr(self):
        with mock.patch.object(router_laboratorio, 'obtener_lector') as lector, \
                mock.patch.object(router_laboratorio, 'extraer_laboratorio', side_effect=trabajo_bloqueante):
            resultado, pausa = await medir_pausas_del_bucle(
                lambda: router_laboratorio.analizar_laboratorio(
                    archivo=ArchivoFalso('hemo.pdf'), especie='Perro', _claims={}))

        self.assertEqual({'ok': True}, resultado)
        self.assertLess(pausa, PAUSA_MAXIMA)
        lector.assert_not_called()

    async def test_diagnostico_no_bloquea_el_bucle(self):
        with mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, '_combinar_predicciones', return_value=router_diagnostico.RadiografiResult()), \
                mock.patch.object(router_diagnostico, '_parse_lab', return_value=None), \
                mock.patch.object(router_diagnostico, 'build_messages', return_value=('escenario', [])), \
                mock.patch.object(router_diagnostico, '_sse_stream', side_effect=stream_sin_llm), \
                mock.patch.object(router_diagnostico, 'obtener_lector', return_value=object()), \
                mock.patch.object(router_diagnostico, 'extraer_laboratorio', side_effect=trabajo_bloqueante), \
                mock.patch.object(predictor, 'predict', side_effect=trabajo_bloqueante):
            _, pausa = await medir_pausas_del_bucle(
                diagnostico_completo)

        self.assertLess(pausa, PAUSA_MAXIMA)


if __name__ == '__main__':
    unittest.main()
