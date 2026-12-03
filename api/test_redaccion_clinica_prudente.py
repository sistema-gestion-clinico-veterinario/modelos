from api.diagnostico import (
    DiagnosticoRequest,
    RadiografiResult,
    SYSTEM_PROMPT,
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
    assert 'Categorías automatizadas para revisión' in prompt
    assert 'no la presentes como un hallazgo observado' in prompt
    assert 'no constituye un reporte radiológico' in prompt
    assert 'Redacta un reporte radiológico preliminar' not in prompt
    assert 'se identifican hallazgos compatibles' not in SYSTEM_PROMPT
