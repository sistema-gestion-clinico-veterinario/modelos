from api.diagnostico import (
    DiagnosticoRequest,
    RadiografiResult,
    SYSTEM_PROMPT,
    build_messages,
    build_prompt,
)


def test_la_categoria_automatizada_no_se_presenta_como_hallazgo_observado():
    request = DiagnosticoRequest(
        motivo_consulta='Paciente con tos persistente registrada durante la atención.',
        especie='Perro',
        n_radiografias=1,
        radiografia=RadiografiResult(
            diagnoses=['alveolar_pattern'],
            predictions={
                'alveolar_pattern': {
                    'label': 'Patrón alveolar',
                    'probability': 0.81,
                    'threshold': 0.56,
                    'margin': 0.25,
                    'positive': True,
                }
            },
        ),
    )

    escenario, prompt = build_prompt(request)

    assert escenario == 'HC_Radiografia'
    assert 'Resultado del modelo y significado técnico' in prompt
    assert 'No copies la ficha completa' in prompt
    assert 'no muestres números de consulta ni fechas' in prompt
    assert 'no la presentes como un hallazgo observado' in prompt
    assert 'no constituye un reporte radiológico' in prompt
    assert 'Redacta un reporte radiológico preliminar' not in prompt
    assert 'se identifican hallazgos compatibles' not in SYSTEM_PROMPT
    assert 'No existe soporte visual suficiente' in SYSTEM_PROMPT
    assert 'Evidencia visual a favor' in SYSTEM_PROMPT


def test_las_radiografias_se_envian_a_la_revision_visual_de_openai():
    request = DiagnosticoRequest(
        motivo_consulta='Paciente con tos persistente registrada durante la atención.',
        especie='Perro',
        n_radiografias=1,
        radiografia=RadiografiResult(
            diagnoses=['alveolar_pattern'],
            predictions={'alveolar_pattern': {'positive': True}},
        ),
        radiografias_imagenes=[{
            'filename': 'torax-lateral.jpg',
            'data_url': 'data:image/jpeg;base64,ZmFrZQ==',
        }],
    )

    _, messages = build_messages(request)
    contenido = messages[1]['content']

    assert isinstance(contenido, list)
    assert any(item.get('type') == 'image_url' for item in contenido)
    assert any(
        item.get('type') == 'text' and 'Contrasta cada imagen adjunta' in item.get('text', '')
        for item in contenido
    )
    assert 'No uses barras verticales' in SYSTEM_PROMPT
