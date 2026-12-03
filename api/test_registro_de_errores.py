import unittest
from unittest import mock

import router_diagnostico
from archivo_falso import ArchivoFalso
from predictor import predictor

REGISTRO = 'router_diagnostico'
PREDICCION = {'predictions': {}, 'diagnoses': []}


async def stream_sin_llm(*_args, **_kwargs):
    yield 'data: {"type":"done"}\n\n'


async def diagnosticar(radiografias=(), hemogramas=()):
    respuesta = await router_diagnostico.generar_diagnostico(
        motivo_consulta='tos persistente desde hace una semana', especie='Perro', nombre_paciente=None,
        edad=None, sexo=None, peso=None,
        archivo_radiografia=list(radiografias), archivo_hemograma=list(hemogramas), _claims={})
    awaitable = [trozo async for trozo in respuesta.body_iterator]
    return respuesta, awaitable


class RadiografiasTest(unittest.IsolatedAsyncioTestCase):

    def test_concordancia_resume_coincidencias_y_diferencias_entre_proyecciones(self):
        predicciones = [
            {'predictions': {
                'cardiomegaly': {'label': 'Cardiomegalia', 'probability': 0.82,
                                 'threshold': 0.77, 'positive': True},
                'alveolar_pattern': {'label': 'Patrón alveolar', 'probability': 0.60,
                                     'threshold': 0.56, 'positive': True},
            }},
            {'predictions': {
                'cardiomegaly': {'label': 'Cardiomegalia', 'probability': 0.79,
                                 'threshold': 0.77, 'positive': True},
                'alveolar_pattern': {'label': 'Patrón alveolar', 'probability': 0.40,
                                     'threshold': 0.56, 'positive': False},
            }},
        ]

        resultado = router_diagnostico._concordancia_proyecciones(predicciones)

        self.assertEqual(2, resultado['total_radiographs'])
        self.assertEqual('concordant', resultado['overall_status'])
        cardiomegalia = next(item for item in resultado['classes']
                             if item['class_name'] == 'cardiomegaly')
        alveolar = next(item for item in resultado['classes']
                        if item['class_name'] == 'alveolar_pattern')
        self.assertEqual('concordant', cardiomegalia['status'])
        self.assertEqual(2, cardiomegalia['positive_count'])
        self.assertEqual('partial', alveolar['status'])
        self.assertEqual(0.50, alveolar['mean_probability'])

    async def test_el_primer_evento_se_envia_antes_de_la_inferencia(self):
        flujo = router_diagnostico._diagnostico_stream(
            'tos persistente desde hace una semana', 'Perro', None, None, None, None,
            [('radio.png', '.png', b'contenido')], [],
        )

        primero = await anext(flujo)
        await flujo.aclose()

        self.assertIn('"type": "status"', primero)
        self.assertIn('procesando_radiografias', primero)

    async def test_la_evidencia_radiografica_llega_antes_de_procesar_el_hemograma(self):
        prediccion = {
            'predictions': {},
            'diagnoses': [],
            'technical_conclusion': 'Sin categorías sobre umbral.',
        }
        flujo = router_diagnostico._diagnostico_stream(
            'tos persistente desde hace una semana', 'Perro', None, None, None, None,
            [('radio.png', '.png', b'contenido', {'consulta_id': 8, 'archivo_id': 21})],
            [('hemo.png', '.png', b'contenido')],
        )

        with mock.patch.object(router_diagnostico, 'inferir', new=mock.AsyncMock(return_value=prediccion)), \
                mock.patch.object(router_diagnostico, '_combinar_predicciones',
                                  return_value=router_diagnostico.RadiografiResult()):
            await anext(flujo)
            evidencia = await anext(flujo)
            await flujo.aclose()

        self.assertIn('"type": "model_result"', evidencia)
        self.assertIn('"analysis_id": "8:21"', evidencia)
        self.assertIn('"consulta_id": 8', evidencia)

    async def test_una_radiografia_que_falla_deja_un_registro_y_las_demas_se_procesan(self):
        combinar = mock.patch.object(router_diagnostico, '_combinar_predicciones',
                                     return_value=router_diagnostico.RadiografiResult())
        prediccion = mock.patch.object(predictor, 'predict', side_effect=[ValueError('imagen corrupta'), PREDICCION])
        with mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, 'build_messages', return_value=('escenario', [])), \
                mock.patch.object(router_diagnostico, '_sse_stream', side_effect=stream_sin_llm), \
                combinar as combinar_mock, prediccion:
            with self.assertLogs(REGISTRO, level='WARNING') as captura:
                await diagnosticar(radiografias=[
                    ArchivoFalso('maria_perez_pecho.png', b'a'),
                    ArchivoFalso('maria_perez_lateral.png', b'b'),
                ])

        self.assertEqual(1, len(captura.records))
        mensaje = captura.records[0].getMessage()
        self.assertIn('Radiografia 1 de 2', mensaje)
        self.assertIn('.png', mensaje)
        self.assertNotIn('maria_perez', mensaje)
        self.assertIsNotNone(captura.records[0].exc_info)
        self.assertIn('imagen corrupta', str(captura.records[0].exc_info[1]))
        combinar_mock.assert_called_once_with([PREDICCION])

    async def test_si_todas_fallan_se_registra_cada_una_y_la_respuesta_no_cambia(self):
        with mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, 'build_messages', return_value=('escenario', [])), \
                mock.patch.object(router_diagnostico, '_sse_stream', side_effect=stream_sin_llm), \
                mock.patch.object(predictor, 'predict', side_effect=RuntimeError('fallo')):
            with self.assertLogs(REGISTRO, level='WARNING') as captura:
                respuesta, _ = await diagnosticar(radiografias=[ArchivoFalso('a.png', b'a'), ArchivoFalso('b.png', b'b')])

        self.assertEqual(2, len(captura.records))
        self.assertEqual('text/event-stream', respuesta.media_type)

    async def test_sin_fallos_no_se_registra_nada(self):
        with mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, 'build_messages', return_value=('escenario', [])), \
                mock.patch.object(router_diagnostico, '_sse_stream', side_effect=stream_sin_llm), \
                mock.patch.object(router_diagnostico, '_combinar_predicciones',
                                  return_value=router_diagnostico.RadiografiResult()), \
                mock.patch.object(predictor, 'predict', return_value=PREDICCION):
            with self.assertNoLogs(REGISTRO, level='WARNING'):
                await diagnosticar(radiografias=[ArchivoFalso('a.png', b'a')])


class HemogramasTest(unittest.IsolatedAsyncioTestCase):

    async def _con_extraccion(self, **extraccion):
        with mock.patch.object(router_diagnostico, '_get_client', return_value=object()), \
                mock.patch.object(router_diagnostico, 'build_messages', return_value=('escenario', [])), \
                mock.patch.object(router_diagnostico, '_sse_stream', side_effect=stream_sin_llm), \
                mock.patch.object(router_diagnostico, 'obtener_lector', return_value=object()), \
                mock.patch.object(router_diagnostico, 'extraer_laboratorio', **extraccion):
            return await diagnosticar(hemogramas=[ArchivoFalso('luis_gomez_sangre.png', b'x')])

    async def test_un_hemograma_cuya_extraccion_falla_deja_un_registro(self):
        with self.assertLogs(REGISTRO, level='WARNING') as captura:
            await self._con_extraccion(side_effect=OSError('sin memoria'))

        self.assertEqual(1, len(captura.records))
        mensaje = captura.records[0].getMessage()
        self.assertIn('Hemograma 1 de 1', mensaje)
        self.assertNotIn('luis_gomez', mensaje)
        self.assertIsNotNone(captura.records[0].exc_info)

    async def test_un_hemograma_que_devuelve_error_deja_un_registro_con_el_motivo(self):
        with self.assertLogs(REGISTRO, level='WARNING') as captura:
            await self._con_extraccion(return_value={'error': 'Sin detecciones OCR', 'tipo': 'voucher_imagen'})

        self.assertEqual(1, len(captura.records))
        self.assertIn('Sin detecciones OCR', captura.records[0].getMessage())

    async def test_un_hemograma_valido_no_deja_registro(self):
        with self.assertNoLogs(REGISTRO, level='WARNING'):
            await self._con_extraccion(return_value={'especie': 'Perro'})


class ResultadoInvalidoTest(unittest.TestCase):

    def test_un_resultado_con_formato_invalido_se_descarta_y_se_registra_sin_el_valor(self):
        with self.assertLogs(REGISTRO, level='WARNING') as captura:
            resultado = router_diagnostico._parse_lab({'alertas': 'DATO-DEL-PACIENTE'})

        self.assertIsNone(resultado)
        mensaje = captura.records[0].getMessage()
        self.assertIn('ValidationError', mensaje)
        self.assertIn('alertas', mensaje)
        self.assertNotIn('DATO-DEL-PACIENTE', mensaje)

    def test_un_resultado_valido_no_deja_registro(self):
        with self.assertNoLogs(REGISTRO, level='WARNING'):
            self.assertIsNotNone(router_diagnostico._parse_lab({'especie': 'Perro'}))


if __name__ == '__main__':
    unittest.main()
