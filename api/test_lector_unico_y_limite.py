import threading
import unittest
from unittest import mock

from fastapi import HTTPException

import archivos_subidos
import lector_ocr
import router
import router_diagnostico
import router_laboratorio
from archivo_falso import ArchivoFalso
from predictor import predictor

MEGABYTE = 1024 * 1024


async def consumir(respuesta):
    return [trozo async for trozo in respuesta.body_iterator]


async def stream_sin_llm(*_args, **_kwargs):
    yield 'data: {"type":"done"}\n\n'


class LectorUnicoTest(unittest.TestCase):

    def setUp(self):
        lector_ocr._lector = None

    def tearDown(self):
        lector_ocr._lector = None

    def test_el_lector_se_crea_una_sola_vez(self):
        with mock.patch('easyocr.Reader') as constructor:
            primero = lector_ocr.obtener_lector()
            segundo = lector_ocr.obtener_lector()

        self.assertIs(primero, segundo)
        constructor.assert_called_once_with(['es', 'en'], gpu=False, verbose=False)

    def test_varios_hilos_no_crean_mas_de_un_lector(self):
        recibidos = []
        with mock.patch('easyocr.Reader') as constructor:
            hilos = [threading.Thread(target=lambda: recibidos.append(lector_ocr.obtener_lector())) for _ in range(12)]
            [h.start() for h in hilos]
            [h.join() for h in hilos]

        self.assertEqual(1, constructor.call_count)
        self.assertEqual(1, len({id(r) for r in recibidos}))

    def test_laboratorio_y_diagnostico_comparten_el_mismo_lector(self):
        usados = []

        def capturar(_ruta, especie=None, reader=None):
            usados.append(reader)
            return {'ok': True}

        with mock.patch('easyocr.Reader') as constructor, \
                mock.patch.object(router_laboratorio, 'extraer_laboratorio', side_effect=capturar), \
                mock.patch.object(router_diagnostico, 'extraer_laboratorio', side_effect=capturar):
            router_laboratorio._extraer('hemo.png', 'Perro', True)
            router_diagnostico._extraer_laboratorio('hemo.png', 'Perro', True)

        self.assertEqual(2, len(usados))
        self.assertIs(usados[0], usados[1])
        self.assertEqual(1, constructor.call_count)

    def test_sin_ocr_no_se_crea_ningun_lector(self):
        with mock.patch('easyocr.Reader') as constructor, \
                mock.patch.object(router_laboratorio, 'extraer_laboratorio', return_value={'ok': True}):
            router_laboratorio._extraer('hemo.pdf', 'Perro', False)

        constructor.assert_not_called()


class LeerArchivoTest(unittest.IsolatedAsyncioTestCase):

    async def test_devuelve_el_contenido_completo_en_varios_trozos(self):
        contenido = bytes(range(256)) * (3 * MEGABYTE // 256 + 7)

        resultado = await archivos_subidos.leer_archivo(ArchivoFalso('a.png', contenido), 10 * MEGABYTE)

        self.assertEqual(contenido, resultado)

    async def test_un_archivo_vacio_devuelve_bytes_vacios(self):
        self.assertEqual(b'', await archivos_subidos.leer_archivo(ArchivoFalso('a.png', b'')))

    async def test_un_archivo_del_tamano_exacto_se_acepta(self):
        contenido = b'x' * MEGABYTE

        self.assertEqual(contenido, await archivos_subidos.leer_archivo(ArchivoFalso('a.png', contenido), MEGABYTE))

    async def test_un_byte_de_mas_se_rechaza_con_413(self):
        archivo = ArchivoFalso('a.png', b'x' * (MEGABYTE + 1))

        with self.assertRaises(HTTPException) as contexto:
            await archivos_subidos.leer_archivo(archivo, MEGABYTE)

        self.assertEqual(413, contexto.exception.status_code)

    async def test_si_se_conoce_el_tamano_se_rechaza_sin_leer(self):
        archivo = ArchivoFalso('a.png', b'x' * (2 * MEGABYTE), declarar_tamano=True)

        with self.assertRaises(HTTPException) as contexto:
            await archivos_subidos.leer_archivo(archivo, MEGABYTE)

        self.assertEqual(413, contexto.exception.status_code)
        self.assertEqual(0, archivo.lecturas)

    async def test_sin_leer_mas_alla_del_limite_cuando_no_se_conoce_el_tamano(self):
        archivo = ArchivoFalso('a.png', b'x' * (50 * MEGABYTE))

        with self.assertRaises(HTTPException):
            await archivos_subidos.leer_archivo(archivo, 2 * MEGABYTE)

        self.assertLessEqual(archivo.lecturas, 4)

    async def test_el_limite_por_defecto_es_el_del_backend(self):
        self.assertEqual(21 * MEGABYTE, archivos_subidos.TAMANO_MAXIMO_BYTES)


class EndpointsConLimiteTest(unittest.IsolatedAsyncioTestCase):

    async def test_radiografia_demasiado_grande_responde_413_sin_inferir(self):
        with mock.patch.object(archivos_subidos, 'TAMANO_MAXIMO_BYTES', 1024), \
                mock.patch.object(predictor, 'predict') as inferencia:
            with self.assertRaises(HTTPException) as contexto:
                await router.predict_radiografia(file=ArchivoFalso('radio.png', b'x' * 2048), _claims={})

        self.assertEqual(413, contexto.exception.status_code)
        inferencia.assert_not_called()

    async def test_laboratorio_demasiado_grande_responde_413_sin_extraer(self):
        with mock.patch.object(archivos_subidos, 'TAMANO_MAXIMO_BYTES', 1024), \
                mock.patch.object(router_laboratorio, 'extraer_laboratorio') as extraccion:
            with self.assertRaises(HTTPException) as contexto:
                await router_laboratorio.analizar_laboratorio(
                    archivo=ArchivoFalso('hemo.png', b'x' * 2048), especie='Perro', _claims={})

        self.assertEqual(413, contexto.exception.status_code)
        extraccion.assert_not_called()

    async def test_diagnostico_aplica_un_limite_total_a_todos_los_archivos(self):
        with mock.patch.object(router_diagnostico, 'TAMANO_MAXIMO_BYTES', 1000), \
                mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, '_combinar_predicciones', return_value=router_diagnostico.RadiografiResult()), \
                mock.patch.object(router_diagnostico, 'extraer_laboratorio') as extraccion, \
                mock.patch.object(predictor, 'predict', return_value={'ok': True}):
            with self.assertRaises(HTTPException) as contexto:
                await router_diagnostico.generar_diagnostico(
                    motivo_consulta='tos persistente desde hace una semana', especie='Perro', nombre_paciente=None,
                    edad=None, sexo=None, peso=None,
                    archivo_radiografia=[ArchivoFalso('radio.png', b'x' * 600)],
                    archivo_hemograma=[ArchivoFalso('hemo.png', b'x' * 600)],
                    _claims={})

        self.assertEqual(413, contexto.exception.status_code)
        extraccion.assert_not_called()

    async def test_diagnostico_acepta_archivos_que_suman_menos_del_limite(self):
        with mock.patch.object(router_diagnostico, 'TAMANO_MAXIMO_BYTES', 1000), \
                mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, '_combinar_predicciones', return_value=router_diagnostico.RadiografiResult()), \
                mock.patch.object(router_diagnostico, '_parse_lab', return_value=None), \
                mock.patch.object(router_diagnostico, 'build_messages', return_value=('escenario', [])), \
                mock.patch.object(router_diagnostico, '_sse_stream', side_effect=stream_sin_llm), \
                mock.patch.object(router_diagnostico, 'obtener_lector', return_value=object()), \
                mock.patch.object(router_diagnostico, 'extraer_laboratorio', return_value={'ok': True}) as extraccion, \
                mock.patch.object(predictor, 'predict', return_value={'ok': True}):
            respuesta = await router_diagnostico.generar_diagnostico(
                motivo_consulta='tos persistente desde hace una semana', especie='Perro', nombre_paciente=None,
                edad=None, sexo=None, peso=None,
                archivo_radiografia=[ArchivoFalso('radio.png', b'x' * 400)],
                archivo_hemograma=[ArchivoFalso('hemo.png', b'x' * 400)],
                _claims={})
            await consumir(respuesta)

        extraccion.assert_called_once()


if __name__ == '__main__':
    unittest.main()
