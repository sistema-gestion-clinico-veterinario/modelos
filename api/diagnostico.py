from __future__ import annotations
import base64
import io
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
    'Actúas como asistente de redacción clínica para un médico veterinario. Recibes la historia '
    'clínica, resultados de laboratorio, salidas estructuradas de un clasificador y las imágenes '
    'radiográficas originales o representaciones PNG obtenidas de archivos DICOM. Tu tarea es '
    'realizar una segunda lectura visual cuidadosa y redactar una interpretación veterinaria extensa, '
    'precisa y útil para la toma de decisiones clínicas. Responde siempre en español.\n'
    'REGLAS OBLIGATORIAS DE REDACCIÓN:\n'
    'Escribe en párrafos narrativos completos. Puedes utilizar encabezados clínicos breves para '
    'ordenar el informe, pero no uses listas numeradas, viñetas, tablas, apartados telegráficos ni '
    'secuencias del tipo "evidencia a favor / evidencia en contra". Cada párrafo debe desarrollar '
    'la relación entre los signos visibles, el contexto del paciente y su relevancia veterinaria.\n'
    'No menciones porcentajes, puntajes, promedios, márgenes, umbrales, áreas resaltadas ni reglas '
    'internas del clasificador. Tampoco emplees expresiones como "respaldo automatizado", "el modelo '
    'encontró", "superó el umbral", "no delimita una lesión" o frases genéricas equivalentes. El '
    'panel técnico ya presenta esos datos por separado.\n'
    'Basa la lectura radiográfica en la imagen adjunta. Cuando un signo sea realmente visible puedes '
    'usar "se aprecia", "se observa" o "se identifica", describiendo su localización anatómica, '
    'distribución, extensión relativa, simetría y repercusión sobre estructuras vecinas. Si la imagen '
    'no permite sostener un hallazgo, explícalo de forma clínica y específica, indicando qué signo '
    'esperado no está demostrado y qué proyección o técnica ayudaría a resolverlo.\n'
    'En tórax veterinario valora de forma sistemática la calidad y posición, pared torácica, espacio '
    'pleural, campos pulmonares, patrón bronquial, intersticial o alveolar, broncogramas aéreos, signo '
    'de silueta, mediastino, tráquea, silueta cardiaca, contacto esternal, vasos pulmonares y diafragma. '
    'Para efusión pleural revisa líneas de cisura, retracción pulmonar y borramiento de siluetas. Para '
    'cardiomegalia describe la configuración y ocupación torácica sin calcular VHS si faltan proyección '
    'y escala adecuadas. No diagnostiques cardiomiopatía dilatada únicamente con radiografía.\n'
    'Integra especie, edad, sexo, peso, anamnesis, examen físico y evolución sólo cuando estén '
    'registrados. Si existe laboratorio, cita valores alterados con unidad y rango de referencia y '
    'explica su relación fisiopatológica con los signos clínicos y radiográficos. No inventes datos.\n'
    'Los números y fechas de consulta son contexto interno: no los reproduzcas. No incluyas nombres '
    'de archivos. Si varias proyecciones están disponibles, interprétalas como un único estudio, '
    'explicando en prosa la concordancia o discrepancia visual entre ellas.\n'
    'Finaliza con recomendaciones veterinarias concretas y razonadas: correlación con auscultación y '
    'exploración física, proyecciones adicionales, pruebas complementarias, seguimiento o signos de '
    'alarma según lo que realmente muestran los datos. Evita tratamientos farmacológicos específicos '
    'si no existen elementos suficientes para indicarlos. La necesidad de validación profesional debe '
    'quedar integrada de forma natural en el cierre, sin repetir un aviso prefabricado.'
)


RADIO_EXTS: set[str] = {'.dcm', '.dicom', '.png', '.jpg', '.jpeg', '.bmp'}


def _dicom_to_png_bytes(raw: bytes) -> bytes:
    from preprocessing import load_dicom
    img = load_dicom(raw)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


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
            p.append('**Concordancia interna entre proyecciones (no reproducir cifras en la respuesta):**')
            p.append(f"- Estado global: {req.concordancia.get('overall_status', 'no determinado')}")
            for item in req.concordancia.get('classes', []):
                p.append(
                    f"- {item.get('class_label', item.get('class_name'))}: "
                    f"estado {item.get('status', 'no determinado')}."
                )
            p.append(
                '*Usa este dato sólo para orientar la comparación visual entre imágenes. En la '
                'respuesta explica la concordancia mediante signos radiográficos, nunca mediante cifras.*\n'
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

    ESTILO = (
        'Usa encabezados clínicos breves y desarrolla debajo párrafos amplios, cohesionados y '
        'específicos. No utilices numeración, viñetas, tablas ni frases aisladas. El perfil del '
        'paciente debe quedar integrado en una oración clínica, no en una ficha enumerada.'
    )

    tareas = {
        'HC_solo': (
            f'{ESTILO} Redacta una síntesis narrativa que integre el perfil del paciente, la '
            'anamnesis, los hallazgos del examen físico y la evolución disponible. Desarrolla en '
            'prosa las consideraciones clínicas razonables, los estudios complementarios útiles, '
            'las recomendaciones iniciales y los signos de alarma pertinentes.'
        ),
        'HC_Hemograma': (
            f'{ESTILO} Integra la historia clínica con una interpretación fisiopatológica detallada '
            'del laboratorio. Cita en el texto cada valor alterado con unidad y referencia, explica '
            'su significado para la especie y el perfil del paciente, y concluye con estudios '
            'complementarios, seguimiento, recomendaciones clínicas y limitaciones relevantes.'
        ),
        'HC_Radiografia': (
            f'{ESTILO} Redacta una lectura radiográfica veterinaria detallada basada en la inspección '
            'directa de todas las imágenes adjuntas. Describe primero calidad técnica y proyección '
            'cuando sean reconocibles; después analiza de forma sistemática espacio pleural, campos '
            'pulmonares, vías aéreas, mediastino, silueta cardiaca, vasculatura y diafragma. Integra '
            'las distintas proyecciones en un único razonamiento, contrasta visualmente las categorías '
            'señaladas sin mencionar resultados numéricos y correlaciona los signos con la historia '
            'clínica. Cierra con diferenciales razonados, limitaciones específicas, estudios adicionales '
            'y recomendaciones clínicas concretas.'
        ),
        'HC_Hemograma_Radiografia': (
            f'{ESTILO} Produce una interpretación veterinaria integrada y extensa. Realiza una lectura '
            'sistemática de las radiografías, relaciona los signos visibles con anamnesis y examen '
            'físico, e incorpora cada alteración del hemograma o la bioquímica con su valor, unidad, '
            'referencia y significado fisiopatológico. Explica concordancias y discrepancias entre '
            'proyecciones sin mencionar puntajes del clasificador. Concluye en prosa con diferenciales '
            'razonados, limitaciones concretas, pruebas complementarias, seguimiento y recomendaciones '
            'clínicas proporcionales a los hallazgos.'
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
                'Realiza una lectura visual veterinaria directa y sistemática de todas las imágenes. '
                'Las imágenes procedentes de DICOM han sido convertidas a una representación visual '
                'de alta calidad conservando su escala de grises; interpreta los píxeles visibles y '
                'usa los metadatos proporcionados sólo cuando sean coherentes. Redacta un único '
                'informe narrativo, detallado y clínicamente razonado. No menciones cifras ni el '
                'funcionamiento interno del clasificador.'
            ),
        })
        for index, imagen in enumerate(imagenes, start=1):
            contenido.append({
                'type': 'text',
                'text': f"Imagen radiográfica {index} para revisión visual interna.",
            })
            contenido.append({
                'type': 'image_url',
                'image_url': {'url': imagen['data_url'], 'detail': 'high'},
            })
    return escenario, [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': contenido},
    ]
