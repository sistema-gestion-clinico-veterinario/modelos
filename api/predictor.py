import base64
import threading
import time
from io import BytesIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from config import CLASSES, NUM_CLASSES, DROPOUT, THRESHOLDS, CKPT_PATH, TRANSFORM
from preprocessing import prepare_with_quality, extract_dicom_metadata


CLASS_LABELS = {
    'alveolar_pattern': 'Patrón alveolar',
    'bronchial_pattern': 'Patrón bronquial',
    'pleural_effusion': 'Efusión pleural',
    'cardiomegaly': 'Cardiomegalia',
    'no_finding': 'Sin hallazgos',
}


def _jpeg_data_url(image: Image.Image, quality: int = 82) -> str:
    buffer = BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    return f'data:image/jpeg;base64,{encoded}'


def _overlay_gradcam(image: Image.Image, cam: np.ndarray) -> Image.Image:
    """Superpone un mapa azul-amarillo-rojo sin afirmar segmentación anatómica."""
    base = np.asarray(image.convert('RGB').resize((224, 224)), dtype=np.float32)
    heat = np.zeros_like(base)
    heat[:, :, 0] = np.clip(cam * 2.0, 0.0, 1.0) * 255.0
    heat[:, :, 1] = np.clip(1.0 - np.abs(cam - 0.5) * 2.0, 0.0, 1.0) * 220.0
    heat[:, :, 2] = np.clip((1.0 - cam) * 2.0, 0.0, 1.0) * 255.0
    overlay = np.clip(base * 0.58 + heat * 0.42, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay, mode='RGB')


class ModelPredictor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model  = None
        # DenseNet y sus hooks de Grad-CAM son compartidos por todas las peticiones.
        # La inferencia se ejecuta en un hilo; serializarla evita que dos solicitudes
        # mezclen activaciones o retiren el hook de la otra.
        self._inference_lock = threading.Lock()

    def load(self):
        m = models.densenet121(weights=None, memory_efficient=True)
        m.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(m.classifier.in_features, NUM_CLASSES)
        )
        m.load_state_dict(torch.load(CKPT_PATH, map_location=self.device))
        m.eval()
        self.model = m.to(self.device)
        print(f'[predictor] Modelo cargado — device: {self.device}')

    @staticmethod
    def _explanation_indices(probabilities: np.ndarray) -> list[int]:
        pathological = list(range(max(0, len(CLASSES) - 1)))
        positives = [
            i for i in pathological
            if float(probabilities[i]) >= THRESHOLDS.get(CLASSES[i], 0.5)
        ]
        ranked_pathological = sorted(
            pathological,
            key=lambda i: float(probabilities[i]) - THRESHOLDS.get(CLASSES[i], 0.5),
            reverse=True,
        )
        selected = sorted(
            positives,
            key=lambda i: float(probabilities[i]) - THRESHOLDS.get(CLASSES[i], 0.5),
            reverse=True,
        )[:3]
        no_finding = CLASSES.index('no_finding') if 'no_finding' in CLASSES else None
        if not selected and no_finding is not None \
                and float(probabilities[no_finding]) >= THRESHOLDS.get('no_finding', 0.5):
            selected.append(no_finding)
        for index in ranked_pathological:
            if len(selected) >= 3:
                break
            if index not in selected:
                selected.append(index)
        if selected:
            return selected
        return []

    @staticmethod
    def _normalizar_cam(cam: torch.Tensor) -> torch.Tensor:
        cam_min, cam_max = cam.min(), cam.max()
        return (cam - cam_min) / (cam_max - cam_min + 1e-8)

    def _forward_with_gradcams(self, tensor: torch.Tensor) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        if not hasattr(self.model, 'features'):
            with torch.no_grad():
                probabilities = torch.sigmoid(self.model(tensor))[0]
            indices = self._explanation_indices(probabilities.detach().cpu().numpy())
            return probabilities.detach(), {
                index: torch.zeros((224, 224), dtype=torch.float32) for index in indices
            }

        activations: list[torch.Tensor] = []

        def capture(_module, _inputs, output):
            activations.append(output)

        handle = self.model.features.register_forward_hook(capture)
        try:
            with torch.enable_grad():
                logits = self.model(tensor)
                probabilities = torch.sigmoid(logits)[0]
                indices = self._explanation_indices(probabilities.detach().cpu().numpy())
                cams: dict[int, torch.Tensor] = {}
                for position, class_index in enumerate(indices):
                    gradients = torch.autograd.grad(
                        logits[0, class_index],
                        activations[0],
                        retain_graph=position < len(indices) - 1,
                    )[0]
                    weights = gradients.mean(dim=(2, 3), keepdim=True)
                    cam = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
                    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
                    cams[class_index] = self._normalizar_cam(cam).detach().cpu()
                return probabilities.detach(), cams
        finally:
            handle.remove()

    @staticmethod
    def _visual_focus(cam: np.ndarray) -> dict:
        weights = np.clip(cam.astype(np.float64), 0.0, None)
        total = float(weights.sum())
        if total <= 1e-8:
            return {'x_percent': 50.0, 'y_percent': 50.0, 'zone': 'centro de la imagen'}
        yy, xx = np.indices(weights.shape)
        x = float((xx * weights).sum() / total / max(1, weights.shape[1] - 1) * 100.0)
        y = float((yy * weights).sum() / total / max(1, weights.shape[0] - 1) * 100.0)
        horizontal = 'izquierdo' if x < 40 else 'derecho' if x > 60 else 'central'
        vertical = 'superior' if y < 40 else 'inferior' if y > 60 else 'medio'
        return {
            'x_percent': round(x, 1),
            'y_percent': round(y, 1),
            'zone': f'sector visual {vertical} {horizontal}',
        }

    @staticmethod
    def _technical_conclusion(predictions: dict, diagnoses: list[str]) -> str:
        positives = [
            (name, data) for name, data in predictions.items()
            if data.get('positive') and name != 'no_finding'
        ]
        positives.sort(key=lambda item: item[1].get('margin', 0), reverse=True)
        if not positives:
            return (
                'Ninguna de las categorías patológicas evaluadas superó su umbral específico. '
                'Esto no equivale a una radiografía normal ni descarta enfermedades fuera del clasificador.'
            )
        fragments = [
            f"{data['label']} ({data['probability'] * 100:.1f}% frente a {data['threshold'] * 100:.1f}%; "
            f"margen {data['margin'] * 100:+.1f} puntos)"
            for _, data in positives
        ]
        return 'El modelo encontró respaldo automatizado para ' + '; '.join(fragments) + '.'

    def predict(self, file_bytes: bytes, filename: str) -> dict:
        if self.model is None:
            raise RuntimeError('Modelo no cargado. Llama a load() primero.')

        t0 = time.time()
        img, file_type, image_quality = prepare_with_quality(file_bytes, filename)
        tensor = TRANSFORM(img).unsqueeze(0).to(self.device)

        with self._inference_lock:
            probabilities, cam_tensors = self._forward_with_gradcams(tensor)
            probs = probabilities.cpu().numpy()

        predictions = {}
        diagnoses   = []
        for i, cls in enumerate(CLASSES):
            thr      = THRESHOLDS.get(cls, 0.5)
            prob     = float(probs[i])
            positive = prob >= thr
            predictions[cls] = {
                'label':       CLASS_LABELS.get(cls, cls),
                'probability': round(prob, 4),
                'positive':    positive,
                'threshold':   thr,
                'margin':      round(prob - thr, 4),
            }
            if positive:
                diagnoses.append(cls)

        original_data_url = _jpeg_data_url(img)
        explanations = []
        for explanation_index, cam_tensor in cam_tensors.items():
            explanation_class = CLASSES[explanation_index]
            data = predictions[explanation_class]
            cam = cam_tensor.numpy()
            highlighted_area = float((cam >= 0.60).mean() * 100.0)
            focus = self._visual_focus(cam)
            if data['positive'] and explanation_class != 'no_finding':
                narrative = (
                    f"Para {data['label']}, el modelo obtuvo {data['probability'] * 100:.1f}% frente a su "
                    f"umbral específico de {data['threshold'] * 100:.1f}%, una diferencia de "
                    f"{data['margin'] * 100:+.1f} puntos. La mayor influencia visual se concentra en el "
                    f"{focus['zone']} y el mapa resalta {highlighted_area:.1f}% de la imagen procesada. "
                    'El mapa explica la decisión del clasificador; no delimita una lesión ni confirma un diagnóstico.'
                )
            elif explanation_class == 'no_finding' and data['positive']:
                narrative = (
                    f"{data['label']} alcanzó {data['probability'] * 100:.1f}% frente a su umbral de "
                    f"{data['threshold'] * 100:.1f}%. Este resultado solo se refiere a las categorías "
                    'evaluadas por el clasificador y no descarta otros hallazgos radiográficos.'
                )
            else:
                narrative = (
                    f"Mapa exploratorio de {data['label']}: el puntaje fue {data['probability'] * 100:.1f}% "
                    f"y quedó bajo su umbral de {data['threshold'] * 100:.1f}% por "
                    f"{abs(data['margin']) * 100:.1f} puntos. Se muestra para comparar la atención visual "
                    'del modelo; no representa un hallazgo positivo.'
                )
            explanations.append({
                'class_name': explanation_class,
                'class_label': data['label'],
                'probability': data['probability'],
                'threshold': data['threshold'],
                'margin': data['margin'],
                'positive': data['positive'],
                'heatmap_data_url': _jpeg_data_url(_overlay_gradcam(img, cam)),
                'highlighted_area_percent': round(highlighted_area, 1),
                'focus': focus,
                'narrative': narrative,
                'method': 'Grad-CAM',
            })

        result = {
            'model':        'densenet121',
            'file_type':    file_type,
            'predictions':  predictions,
            'diagnoses':    diagnoses,
            'inference_ms': round((time.time() - t0) * 1000, 2),
            'original_data_url': original_data_url,
            'explanations': explanations,
            # Compatibilidad con clientes publicados antes de la vista multiclase.
            'explanation': {**explanations[0], 'original_data_url': original_data_url},
            'technical_conclusion': self._technical_conclusion(predictions, diagnoses),
        }
        if file_type == 'dicom':
            result['dicom_metadata'] = extract_dicom_metadata(file_bytes)
        else:
            result['image_quality'] = image_quality
        return result


predictor = ModelPredictor()
