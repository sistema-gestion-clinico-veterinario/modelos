from api.diagnostico import (
    DiagnosticoRequest,
    RadiografiResult,
    SYSTEM_PROMPT,
    build_messages,
    build_prompt,
)


def test_la_interpretacion_se_solicita_como_prosa_veterinaria_sin_puntajes():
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
    assert 'lectura radiográfica veterinaria detallada' in prompt
    assert 'campos pulmonares' in prompt
    assert 'sin mencionar resultados numéricos' in prompt
    assert 'No utilices numeración, viñetas, tablas ni frases aisladas' in prompt
    assert 'Escribe en párrafos narrativos completos' in SYSTEM_PROMPT
    assert 'No menciones porcentajes, puntajes, promedios' in SYSTEM_PROMPT
    assert 'No diagnostiques cardiomiopatía dilatada únicamente con radiografía' in SYSTEM_PROMPT
    assert 'evidencia a favor / evidencia en contra' in SYSTEM_PROMPT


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
        item.get('type') == 'text' and 'lectura visual veterinaria directa' in item.get('text', '')
        for item in contenido
    )
    assert not any(
        item.get('type') == 'text' and 'torax-lateral.jpg' in item.get('text', '')
        for item in contenido
    )
    assert 'representaciones PNG obtenidas de archivos DICOM' in SYSTEM_PROMPT
