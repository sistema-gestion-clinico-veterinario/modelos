from __future__ import annotations
import base64
import io
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


CLASES_ES: Dict[str, str] = {
    'alveolar_pattern': 'Patrón alveolar',
    'bronchial_pattern': 'Patrón bronquial',
    'pleural_effusion': 'Efusión pleural',
    'cardiomegaly': 'Cardiomegalia',
    'no_finding': 'Sin hallazgos patológicos',
}

SYSTEM_PROMPT = (
    'Eres un asistente de redacción clínica veterinaria basado en inteligencia artificial. '
    'Tu función es generar una síntesis clínica complementaria para el médico veterinario responsable. '
    'Puedes contrastar visualmente las radiografías adjuntas, pero no emites diagnósticos definitivos. '
    'Trabajas exclusivamente con: (1) las predicciones estructuradas de un modelo CNN '
    '(DenseNet-121 entrenado en radiología veterinaria), (2) los datos clínicos ingresados '
    'por el veterinario, (3) los resultados de laboratorio cuando estén disponibles y '
    '(4) las radiografías adjuntas para una segunda lectura visual asistida. '
    'Toda síntesis que generes debe dejar claro que es un instrumento de apoyo a la '
    'interpretación clínica y que requiere validación del médico veterinario responsable. '
    'REGLAS DE REDACCIÓN — debes cumplirlas siempre:\n'
    '1. INICIA con "## Datos del paciente" y presenta nombre, especie, edad, sexo y peso '
    'en una lista breve, una línea por dato. No uses barras verticales ni una sola línea compacta.\n'
    '2. El resultado técnico del modelo radiográfico se presenta en un panel independiente. '
    'En la síntesis narrativa NO repitas puntuaciones, porcentajes ni umbrales. Cuando una categoría '
    'supere su umbral, escribe únicamente que obtuvo respaldo automatizado en el clasificador; '
    'no conviertas ese resultado en un hallazgo radiológico observado.\n'
    '3. Cuando incluyas laboratorio, cita los VALORES NUMÉRICOS con unidad y rango de referencia. '
    'No generalices: escribe "Hematocrito 18 % (ref. 37-55 %)" en lugar de "anemia grave".\n'
    '4. Correlaciona el perfil del paciente sólo con datos presentes en la historia clínica o el '
    'laboratorio. No inventes asociaciones ni afirmes que edad, sexo, peso o especie confirman '
    'una categoría del clasificador.\n'
    '5. Los encabezados de consulta y sus fechas sirven únicamente para ordenar el contexto. '
    'NO reproduzcas "Consulta 1", "Consulta 2", números de consulta ni fechas en la respuesta. '
    'Sintetiza directamente los signos y antecedentes clínicos relevantes.\n'
    '6. No atribuyas al clasificador observaciones que requieren lectura directa de la imagen. '
    'Nunca escribas "se observa", "se identifica", "hallazgo radiológico" o "compatible con" '
    'basándote únicamente en una categoría automatizada. Usa: "la categoría obtuvo respaldo '
    'automatizado" y "el médico veterinario deberá corroborarlo en la imagen original".\n'
    '7. Evita frases como "el sistema diagnostica", "el diagnóstico es" o "el modelo encontró". '
    'Diferencia siempre los datos clínicos registrados, los valores de laboratorio y las categorías '
    'automatizadas del clasificador.\n'
    '8. Responde siempre en español. No inventes datos ausentes en la información. '
    'Si la información es insuficiente, indícalo explícitamente.\n'
    '9. En la revisión visual describe sólo signos que realmente puedas apreciar y usa terminología '
    'radiológica veterinaria. Para patrón alveolar valora aumento de opacidad de tejido blando, '
    'broncogramas aéreos, distribución lobar y signo de silueta; diferencia estos signos de '
    'subexposición, movimiento o superposición. Para patrón bronquial busca líneas de tranvía y '
    'sombras en anillo. Para efusión pleural valora líneas de cisura, retracción pulmonar, '
    'festoneado y borramiento de siluetas. Para cardiomegalia valora tamaño y forma de la silueta '
    'cardiaca, contacto esternal, elevación traqueal y ocupación torácica, aclarando que no puedes '
    'calcular VHS sin una proyección y escala adecuadas.\n'
    '10. Para cada categoría sobre umbral redacta tres elementos concretos: "Evidencia visual a '
    'favor", "Evidencia visual en contra o no demostrada" y "Conclusión del contraste". Si la '
    'imagen no respalda la categoría, escribe "No existe soporte visual suficiente"; no intentes '
    'justificar automáticamente el resultado del clasificador. No uses frases vagas como "puede '
    'apoyar la categoría automatizada".\n'
    '11. No describas estructuras dentales en un estudio torácico salvo que sean realmente parte '
    'de la proyección. Si los metadatos parecen inconsistentes con el paciente o la imagen, indícalo '
    'sólo en Limitaciones como "los metadatos requieren verificación", sin repetir datos discordantes. '
    'No diagnostiques cardiomiopatía dilatada a partir de una radiografía.'
)


RADIO_EXTS: set[str] = {'.dcm', '.dicom', '.png', '.jpg', '.jpeg', '.bmp'}


def _dicom_to_png_bytes(raw: bytes) -> bytes:
    import numpy as np
    import pydicom
    from PIL import Image
    with tempfile.NamedTemporaryFile(suffix='.dcm', delete=False) as f:
        f.write(raw)
        tmp = f.name
    try:
        ds = pydicom.dcmread(tmp)
        arr = ds.pixel_array.astype(float)
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255.0
        img = Image.fromarray(arr.astype('uint8'))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return buf.getvalue()
    finally:
        os.unlink(tmp)


def image_to_b64(raw: bytes, ext: str) -> str:
    from PIL import Image
    if ext in {'.dcm', '.dicom'}:
        png = _dicom_to_png_bytes(raw)
    else:
        img = Image.open(io.BytesIO(raw))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        png = buf.getvalue()
    return base64.b64encode(png).decode()


# ── Schemas de entrada ──────────────────────────────────────────────────────

class RadiografiResult(BaseModel):
    diagnoses: List[str] = []
    predictions: Dict[str, Any] = {}


class ParametroLab(BaseModel):
    test: str
    valor: float
    unidad: str = ''
    ref_min: Optional[float] = None
    ref_max: Optional[float] = None
    flag: Optional[str] = None
    estado: str = 'normal'


class SeccionLab(BaseModel):
    analizador: str = ''
    parametros: List[ParametroLab] = []


class SeroParm(BaseModel):
    test: str
    resultado: str
    positivo: bool = False


class SeroSec(BaseModel):
    analizador: str = ''
    parametros: List[SeroParm] = []


class LaboratorioResult(BaseModel):
    especie: str = ''
    hematologia: Optional[SeccionLab] = None
    quimica: Optional[SeccionLab] = None
    serologia: Optional[SeroSec] = None
    alertas: List[str] = []
    comentarios_clinicos: List[str] = []
    filename: Optional[str] = None
    source_context: Optional[Dict[str, Any]] = None


class DiagnosticoRequest(BaseModel):
    motivo_consulta: str = Field(..., min_length=10,
                                 description='Motivo de consulta / anamnesis')
    especie: str = Field('Perro', description='Perro | Gato | Otro')
    nombre_paciente: Optional[str] = None
    edad: Optional[str] = None
    sexo: Optional[str] = None
    peso: Optional[str] = None
    n_radiografias: int = 0
    radiografia: Optional[RadiografiResult] = None
    radiografias_detalle: List[Dict[str, Any]] = []
    concordancia: Optional[Dict[str, Any]] = None
    radiografias_imagenes: List[Dict[str, str]] = []
    laboratorio: Optional[List[LaboratorioResult]] = None
    dicom_metadata: Optional[Dict[str, Any]] = None
    image_quality: Optional[Dict[str, Any]] = None


# ── Schema de salida ─────────────────────────────────────────────────────────

class DiagnosticoResponse(BaseModel):
    escenario: str
    respuesta: str
    modelo: str
    tokens_prompt: int
    tokens_respuesta: int
    tokens_total: int


# ── Construcción del prompt ──────────────────────────────────────────────────

def _tiene_lab(lab: Optional[List[LaboratorioResult]]) -> bool:
    if not lab:
        return False
    return any(
        (r.hematologia and r.hematologia.parametros)
        or (r.quimica and r.quimica.parametros)
        or (r.serologia and r.serologia.parametros)
        for r in lab
    )


def _tiene_radio(radio: Optional[RadiografiResult]) -> bool:
    if radio is None:
        return False
    return bool(radio.diagnoses or radio.predictions)


def build_prompt(req: DiagnosticoRequest) -> Tuple[str, str]:
    """Devuelve (escenario, user_prompt)."""
    con_lab   = _tiene_lab(req.laboratorio)
    con_radio = _tiene_radio(req.radiografia) or req.n_radiografias > 0

    if con_lab and con_radio:
        escenario = 'HC_Hemograma_Radiografia'
    elif con_lab:
        escenario = 'HC_Hemograma'
    elif con_radio:
        escenario = 'HC_Radiografia'
    else:
        escenario = 'HC_solo'

    p: List[str] = ['## DATOS DEL PACIENTE\n']
    if req.nombre_paciente:
        p.append(f'**Nombre:** {req.nombre_paciente}')
    p.append(f'**Especie:** {req.especie}')
    if req.edad:
        p.append(f'**Edad:** {req.edad}')
    if req.sexo:
        p.append(f'**Sexo:** {req.sexo}')
    if req.peso:
        p.append(f'**Peso:** {req.peso}')
    p.append(f'\n## HISTORIA CLÍNICA\n')
    p.append(f'{req.motivo_consulta}\n')

    if req.dicom_metadata:
        meta = req.dicom_metadata
        p.append('## METADATOS DEL ESTUDIO RADIOLÓGICO\n')
        labels = {
            'body_part':     'Región evaluada',
            'view_position': 'Proyección',
            'modality':      'Modalidad',
            'institution':   'Institución',
            'kvp':           'Tensión (kVp)',
        }
        for key, label in labels.items():
            if key in meta:
                p.append(f'- {label}: {meta[key]}')
        p.append('')

        TORAX_KEYWORDS = {'chest', 'thorax', 'torax', 'thoracic', 'lung', 'pulmon', 'tórax', 'pulmón'}
        body_raw = meta.get('body_part', '').lower()
        if body_raw and not any(kw in body_raw for kw in TORAX_KEYWORDS):
            region = meta['body_part']
            p.append(
                f'*Nota para la redacción — IMPORTANTE: los metadatos DICOM identifican esta imagen '
                f'como **{region}**, NO como tórax. En la síntesis DEBES nombrar explícitamente esta '
                f'región con esa palabra (ejemplo de frase a usar: "Los metadatos del estudio indican '
                f'que la imagen corresponde a {region.lower()} y no al tórax"). No te limites a decir '
                f'"otra región" o "región diferente": usa el nombre concreto **{region}**. Luego: '
                f'(a) proporciona el análisis disponible con los resultados del modelo, aclarando que '
                f'no son fiables para esta región; '
                f'(b) explica que el modelo CNN fue entrenado exclusivamente en radiología torácica '
                f'veterinaria, por lo que sus predicciones sobre {region.lower()} carecen de validez '
                f'clínica; '
                f'(c) indica que no es posible corroborar alteraciones para {region.lower()} con este '
                f'modelo y que el médico veterinario debe solicitar la evaluación radiológica '
                f'apropiada para esa zona.*\n'
            )

    if con_radio:
        radio = req.radiografia
        n = req.n_radiografias
        s = 's' if n > 1 else ''
        p.append(f'## PREDICCIONES DEL MODELO CNN — {n} radiografía{s} procesada{s}\n')
        p.append('*Modelo: DenseNet-121 entrenado en radiología veterinaria torácica. '
                 'Las predicciones son probabilísticas y no constituyen diagnóstico definitivo.*\n')

        if req.radiografias_detalle:
            p.append('**Placas y atenciones de origen:**')
            for index, detalle in enumerate(req.radiografias_detalle, start=1):
                contexto = detalle.get('source_context') or {}
                fecha = contexto.get('consulta_fecha') or 'fecha no informada'
                motivo = contexto.get('consulta_motivo') or 'motivo no informado'
                descripcion = contexto.get('descripcion')
                archivo = detalle.get('filename') or f'Radiografía {index}'
                linea = f'  - {archivo} — atención {fecha}; motivo: {motivo}'
                if descripcion:
                    linea += f'; descripción del archivo: {descripcion}'
                p.append(linea)
            p.append('')

        if req.concordancia and req.concordancia.get('total_radiographs', 0) > 1:
            p.append('**Concordancia calculada entre proyecciones:**')
            p.append(f"- Estado global: {req.concordancia.get('overall_status', 'no determinado')}")
            for item in req.concordancia.get('classes', []):
                p.append(
                    f"- {item.get('class_label', item.get('class_name'))}: "
                    f"{item.get('positive_count', 0)} de {item.get('evaluated_count', 0)} proyecciones "
                    f"sobre el umbral; promedio {item.get('mean_probability', 0) * 100:.1f}%; "
                    f"rango {item.get('min_probability', 0) * 100:.1f}%–"
                    f"{item.get('max_probability', 0) * 100:.1f}%."
                )
            p.append(
                '*Usa esta concordancia para contrastar proyecciones. No conviertas coincidencia '
                'algorítmica en confirmación diagnóstica y no enumeres consultas ni fechas.*\n'
            )

        if req.dicom_metadata:
            proy = req.dicom_metadata.get('view_position')
            mod  = req.dicom_metadata.get('modality')
            if proy or mod:
                datos_estudio = ' · '.join(filter(None, [
                    f'Proyección: {proy}' if proy else None,
                    f'Modalidad: {mod}' if mod else None,
                ]))
                p.append(
                    f'*Nota para la redacción: el estudio tiene estos datos técnicos — {datos_estudio}. '
                    f'DEBES iniciar la sección de categorías automatizadas con esta línea exacta: '
                    f'"**Datos del estudio:** {datos_estudio}". Luego continúa con las categorías.*\n'
                )

        quality = req.image_quality
        if quality and quality.get('issues'):
            issues_txt = '; '.join(quality['issues'])
            p.append(
                f'*Nota para la redacción: el análisis visual de la imagen PNG/JPG detectó '
                f'las siguientes anomalías: {issues_txt}. '
                f'En la síntesis menciona que la imagen presenta características que no son '
                f'típicas de una radiografía torácica estándar, proporciona el análisis '
                f'disponible con los resultados del modelo, pero indica que no es posible '
                f'confirmar con certeza que corresponde a un estudio radiológico torácico '
                f'y que el médico veterinario debe verificar el archivo antes de interpretar '
                f'estas categorías automatizadas.*\n'
            )
        positivos = [d for d in radio.diagnoses if d != 'no_finding'] if radio else []
        if positivos:
            p.append('**Categorías cuyo puntaje supera su umbral específico:**')
            for d in positivos:
                nombre = CLASES_ES.get(d, d)
                info   = radio.predictions.get(d, {})
                prob   = info.get('probability', 0)
                thr    = info.get('threshold', 0.5)
                p.append(f'  - {nombre}: puntaje {prob:.0%} (umbral específico: {thr:.0%})')
        else:
            p.append('**Resultado CNN:** Sin hallazgos patológicos sobre umbral diagnóstico')

        p.append('\n**Limitaciones del modelo CNN:**')
        p.append('  - Entrenado para radiografía torácica; aplicación en otras regiones reduce precisión')
        p.append(f'  - {"Una sola proyección disponible" if n == 1 else f"{n} proyecciones procesadas de forma independiente"}')
        p.append('  - No incluye información de región anatómica ni posicionamiento del paciente')
        p.append('  - Resultados deben ser validados por el médico veterinario responsable')
        p.append('')

    if con_lab:
        labs = req.laboratorio
        total = len(labs)
        titulo = f'## RESULTADOS DE LABORATORIO ({total} archivos)\n' if total > 1 else '## RESULTADOS DE LABORATORIO\n'
        p.append(titulo)

        for idx, lab in enumerate(labs):
            if total > 1:
                contexto = lab.source_context or {}
                fecha = contexto.get('consulta_fecha')
                origen = f' — atención {fecha}' if fecha else ''
                p.append(f'### Hemograma {idx + 1}{origen}\n')
            if lab.filename:
                p.append(f'*Archivo: {lab.filename}*\n')

            if lab.alertas:
                p.append('**Alertas:**')
                for a in lab.alertas:
                    p.append(f'  ⚠ {a}')
                p.append('')

            if lab.hematologia and lab.hematologia.parametros:
                p.append('**Hematología:**')
                for param in lab.hematologia.parametros:
                    flag = f' [{param.flag}]' if param.flag else ''
                    p.append(f'  - {param.test}: {param.valor} {param.unidad}{flag} → {param.estado}')
                p.append('')

            if lab.quimica and lab.quimica.parametros:
                p.append('**Química sanguínea:**')
                for param in lab.quimica.parametros:
                    flag = f' [{param.flag}]' if param.flag else ''
                    p.append(f'  - {param.test}: {param.valor} {param.unidad}{flag} → {param.estado}')
                p.append('')

            if lab.serologia and lab.serologia.parametros:
                p.append('**Serología:**')
                for param in lab.serologia.parametros:
                    pos = ' ⚠ POSITIVO' if param.positivo else ''
                    p.append(f'  - {param.test}: {param.resultado}{pos}')
                p.append('')

            if lab.comentarios_clinicos:
                p.append('**Comentarios del laboratorio (IDEXX):**')
                for c in lab.comentarios_clinicos:
                    p.append(f'  - {c}')
                p.append('')

    p.append('## SOLICITUD\n')

    AVISO = (
        'Recuerda: eres un asistente de redacción clínica. '
        'No emitas diagnóstico definitivo ni presentes una categoría automatizada como observación '
        'radiológica. Finaliza la síntesis con: "**Nota:** Esta síntesis es complementaria y no '
        'constituye un reporte radiológico. Requiere validación del médico veterinario responsable."'
    )

    CRONOLOGIA = (
        '**Contexto clínico relevante** — presenta especie, edad, sexo y peso en una lista breve. '
        'Después resume únicamente los signos, anamnesis, examen físico, observaciones y cambios '
        'entre consultas que sean necesarios para interpretar el laboratorio o la radiografía. '
        'No copies la ficha completa, no repitas datos administrativos y no muestres números de '
        'consulta ni fechas. Integra la evolución como un único contexto clínico.'
    )

    tareas = {
        'HC_solo': (
            'Redacta una síntesis clínica complementaria con la siguiente estructura:\n'
            f'1. {CRONOLOGIA}\n'
            '2. **Aspectos clínicos para valorar** — posibilidades a considerar sin asignar '
            'probabilidades ni afirmar diagnósticos; susténtalas sólo con datos registrados.\n'
            '3. **Estudios complementarios sugeridos** (laboratorio, imagen u otros)\n'
            '4. **Recomendaciones de manejo inicial**\n'
            '5. **Signos de alarma** que requieren atención veterinaria inmediata\n'
            f'6. {AVISO}'
        ),
        'HC_Hemograma': (
            'Redacta una síntesis clínica complementaria con la siguiente estructura:\n'
            f'1. {CRONOLOGIA}\n'
            '2. **Interpretación de laboratorio** — cita cada parámetro alterado con su valor '
            'exacto y rango de referencia; describe su significado clínico para este perfil '
            'de paciente (especie, edad, sexo, peso).\n'
            '3. **Aspectos clínicos para valorar** — posibilidades a considerar, sustentadas '
            'en los valores del laboratorio, sin asignar probabilidades ni afirmar diagnósticos.\n'
            '4. **Estudios complementarios sugeridos**\n'
            '5. **Recomendaciones terapéuticas orientativas** (a validar por el veterinario)\n'
            '6. **Limitaciones del análisis**\n'
            f'7. {AVISO}'
        ),
        'HC_Radiografia': (
            'Redacta una síntesis clínica complementaria con la siguiente estructura:\n'
            f'1. {CRONOLOGIA}\n'
            '2. **Resultado del modelo y significado técnico** — basándote ÚNICAMENTE en los resultados '
            'estructurados proporcionados. '
            'Si el análisis no reporta categorías sobre su umbral, indica únicamente que no hubo '
            'respaldo automatizado para patrón alveolar, patrón bronquial, efusión pleural o '
            'cardiomegalia. No declares normales otras estructuras ni descartes enfermedades que '
            'el clasificador no evalúa. Si una categoría supera su umbral, indica que obtuvo respaldo '
            'automatizado y que debe corroborarse en la imagen original; no la presentes como un '
            'hallazgo observado ni inventes localización, extensión o gravedad.\n'
            '3. **Interpretación visual de la radiografía** — para cada placa, indica qué signos visuales concretos '
            'apoyan o contradicen las categorías automatizadas. Si prioriza patrón alveolar, revisa '
            'opacidad pulmonar, broncogramas aéreos, distribución y signo de silueta. Revisa también '
            'la silueta cardiaca y declara expresamente cualquier desacuerdo con el clasificador.\n'
            '4. **Limitaciones del estudio** — número de proyecciones disponibles, '
            'región anatómica evaluada y otras consideraciones clínicas relevantes.\n'
            '5. **Correlación clínica para valorar** — relación prudente con los signos registrados, '
            'sin convertir el puntaje del clasificador en probabilidad de enfermedad.\n'
            '6. **Estudios complementarios sugeridos** (proyecciones adicionales, laboratorio)\n'
            '7. **Recomendaciones orientativas** (a validar por el veterinario)\n'
            f'8. {AVISO}'
        ),
        'HC_Hemograma_Radiografia': (
            'Redacta una síntesis clínica complementaria integrada con la siguiente estructura:\n'
            f'1. {CRONOLOGIA}\n'
            '2. **Resultado del modelo y significado técnico** — basándote ÚNICAMENTE en los resultados '
            'estructurados proporcionados. '
            'Si no se reportan categorías sobre su umbral, indica únicamente que no hubo respaldo '
            'automatizado para las cuatro categorías patológicas evaluadas. No declares normales '
            'otras estructuras ni descartes enfermedades fuera del alcance del clasificador. '
            'Si una categoría supera su umbral, indica que obtuvo respaldo automatizado y que debe '
            'corroborarse en la imagen original; no la presentes como un hallazgo observado ni '
            'inventes localización, extensión o gravedad.\n'
            '3. **Interpretación visual de la radiografía** — para cada placa, indica qué signos visuales concretos '
            'apoyan o contradicen las categorías automatizadas. Si prioriza patrón alveolar, revisa '
            'opacidad pulmonar, broncogramas aéreos, distribución y signo de silueta. Revisa también '
            'la silueta cardiaca y declara expresamente cualquier desacuerdo con el clasificador.\n'
            '4. **Interpretación de laboratorio** — cada parámetro alterado con valor exacto '
            'y rango de referencia; significado clínico para este perfil.\n'
            '5. **Correlación clínica integrada** — relaciona categorías automatizadas, laboratorio '
            'e historia clínica sin afirmar que exista una lesión no corroborada.\n'
            '6. **Aspectos clínicos para valorar** — posibilidades sustentadas en los datos reales, '
            'sin ordenarlas como probabilidades de enfermedad ni afirmar diagnósticos.\n'
            '7. **Estudios complementarios sugeridos** (si aplica)\n'
            '8. **Recomendaciones orientativas** (medicación, seguimiento, monitoreo)\n'
            '9. **Limitaciones del estudio**\n'
            f'10. {AVISO}'
        ),
    }
    p.append(tareas[escenario])

    return escenario, '\n'.join(p)


def build_messages(req: DiagnosticoRequest) -> Tuple[str, list]:
    """Devuelve (escenario, messages list para OpenAI)."""
    escenario, text = build_prompt(req)
    contenido: list[dict] = [{'type': 'text', 'text': text}]
    imagenes = req.radiografias_imagenes[:6]
    if imagenes:
        contenido.append({
            'type': 'text',
            'text': (
                '\n## REVISIÓN VISUAL ASISTIDA\n'
                'Contrasta cada imagen adjunta con las categorías automatizadas. Explica qué signos '
                'visuales concretos apoyan o contradicen cada categoría sobre umbral. Separa con '
                'claridad la salida del clasificador de tu observación visual y señala cualquier '
                'desacuerdo. No inventes proyección, localización, mediciones ni gravedad.'
            ),
        })
        for index, imagen in enumerate(imagenes, start=1):
            contenido.append({
                'type': 'text',
                'text': f"Radiografía {index}: {imagen.get('filename', 'archivo sin nombre')}",
            })
            contenido.append({
                'type': 'image_url',
                'image_url': {'url': imagen['data_url'], 'detail': 'high'},
            })
    return escenario, [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': contenido},
    ]
