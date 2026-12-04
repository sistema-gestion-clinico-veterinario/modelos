import io
import unittest
from io import BytesIO
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageChops
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

import preprocessing
from config import CLASSES, IMG_SIZE, TRANSFORM
from predictor import predictor

CALIDAD_POR_DEFECTO = {'parece_radiografia': True, 'issues': []}


def calidad_original(data):
    try:
        img = Image.open(BytesIO(data)).convert('RGB').resize((256, 256), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        diff_rg = np.mean(np.abs(r - g))
        diff_rb = np.mean(np.abs(r - b))
        diff_gb = np.mean(np.abs(g - b))
        color_deviation = float((diff_rg + diff_rb + diff_gb) / 3)

        gray = 0.299 * r + 0.587 * g + 0.114 * b
        contrast = float(gray.std())

        issues = []
        if color_deviation > 15:
            issues.append(
                f'la imagen presenta colores (desviación cromática: {color_deviation:.1f}); '
                f'las radiografías son en escala de grises'
            )
        if contrast < 20:
            issues.append(
                f'el contraste es muy bajo ({contrast:.1f}); '
                f'las radiografías tienen alto contraste'
            )

        return {
            'parece_radiografia': len(issues) == 0,
            'color_deviation': round(color_deviation, 2),
            'contrast': round(contrast, 2),
            'issues': issues,
        }
    except Exception:
        return {'parece_radiografia': True, 'issues': []}


def entrada_original(data):
    gray = Image.open(BytesIO(data)).convert('L').resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    return Image.merge('RGB', [gray, gray, gray])


def codificar(imagen, formato, **opciones):
    buffer = io.BytesIO()
    imagen.save(buffer, format=formato, **opciones)
    return buffer.getvalue()


def imagenes_de_prueba():
    rng = np.random.default_rng(3)
    gris = (rng.normal(110, 40, (200, 300))).clip(0, 255).astype('uint8')
    color = np.zeros((200, 300, 3), dtype='uint8')
    color[:, :100, 0] = 220
    color[:, 100:200, 1] = 200
    color[:, 200:, 2] = 230
    poco_contraste = (128 + rng.normal(0, 3, (200, 300))).clip(0, 255).astype('uint8')
    dieciseis_bits = (rng.normal(30000, 9000, (200, 300))).clip(0, 65535).astype('uint16')
    rgba = np.dstack([color, np.full((200, 300), 200, dtype='uint8')])
    return {
        'png_gris': codificar(Image.fromarray(gris, mode='L'), 'PNG'),
        'png_color': codificar(Image.fromarray(color, mode='RGB'), 'PNG'),
        'png_poco_contraste': codificar(Image.fromarray(poco_contraste, mode='L'), 'PNG'),
        'png_rgba': codificar(Image.fromarray(rgba, mode='RGBA'), 'PNG'),
        'png_paleta': codificar(Image.fromarray(color, mode='RGB').convert('P', palette=Image.ADAPTIVE, colors=64), 'PNG'),
        'png_16_bits': codificar(Image.fromarray(dieciseis_bits), 'PNG'),
        'jpeg_gris': codificar(Image.fromarray(gris, mode='L'), 'JPEG', quality=90),
        'jpeg_color': codificar(Image.fromarray(color, mode='RGB'), 'JPEG', quality=90),
    }


def dicom_pequeno(lado=64):
    rng = np.random.default_rng(5)
    pixeles = (rng.normal(20000, 4000, (lado, lado))).clip(0, 65535).astype('uint16')
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.1'
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b'\0' * 128)
    ds.PatientName = 'Prueba'
    ds.Modality = 'DX'
    ds.Rows, ds.Columns = lado, lado
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = 'MONOCHROME2'
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = pixeles.tobytes()
    ds.is_little_endian, ds.is_implicit_VR = True, False
    buffer = io.BytesIO()
    ds.save_as(buffer, write_like_original=False)
    return buffer.getvalue()


class ResultadosIdenticosTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.imagenes = imagenes_de_prueba()

    def test_la_calidad_es_identica_a_la_original_en_cada_formato(self):
        for nombre, datos in self.imagenes.items():
            with self.subTest(nombre):
                esperado = calidad_original(datos)

                self.assertEqual(esperado, preprocessing.check_image_quality(datos))
                self.assertEqual(esperado, preprocessing.prepare_with_quality(datos, nombre + '.png')[2])

    def test_la_entrada_del_modelo_es_identica_a_la_original(self):
        for nombre, datos in self.imagenes.items():
            with self.subTest(nombre):
                esperada = entrada_original(datos)

                nueva, tipo, _ = preprocessing.prepare_with_quality(datos, nombre + '.png')

                self.assertEqual('image', tipo)
                self.assertEqual(esperada.size, nueva.size)
                self.assertEqual(esperada.mode, nueva.mode)
                self.assertIsNone(ImageChops.difference(esperada, nueva).getbbox())
                self.assertIsNone(ImageChops.difference(esperada, preprocessing.prepare(datos, nombre + '.png')[0]).getbbox())

    def test_unos_bytes_invalidos_dan_la_calidad_por_defecto_y_fallan_al_preparar(self):
        self.assertEqual(CALIDAD_POR_DEFECTO, preprocessing.check_image_quality(b'esto no es una imagen'))
        with self.assertRaises(Exception):
            preprocessing.prepare_with_quality(b'esto no es una imagen', 'a.png')

    def test_una_imagen_truncada_falla_igual_que_antes(self):
        datos = self.imagenes['png_gris'][:200]

        with self.assertRaises(Exception):
            entrada_original(datos)
        with self.assertRaises(Exception):
            preprocessing.prepare_with_quality(datos, 'a.png')
        self.assertEqual(calidad_original(datos), preprocessing.check_image_quality(datos))


class UnaSolaDecodificacionTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.imagenes = imagenes_de_prueba()
        torch.manual_seed(0)
        cls.modelo = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * IMG_SIZE * IMG_SIZE, len(CLASSES)))
        cls.modelo.eval()

    def setUp(self):
        self.modelo_anterior = predictor.model
        self.dispositivo_anterior = predictor.device
        predictor.model = self.modelo
        predictor.device = torch.device('cpu')

    def tearDown(self):
        predictor.model = self.modelo_anterior
        predictor.device = self.dispositivo_anterior

    def test_predecir_una_imagen_la_decodifica_una_sola_vez(self):
        datos = self.imagenes['png_gris']

        with mock.patch.object(Image, 'open', wraps=Image.open) as abrir:
            resultado = predictor.predict(datos, 'radio.png')

        self.assertEqual(1, abrir.call_count)
        self.assertEqual(calidad_original(datos), resultado['image_quality'])
        self.assertEqual('Grad-CAM', resultado['explanation']['method'])
        self.assertTrue(resultado['explanation']['heatmap_data_url'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(3, len(resultado['explanations']))
        self.assertIn('technical_conclusion', resultado)
        for explicacion in resultado['explanations']:
            self.assertIn('narrative', explicacion)
            self.assertIn('focus', explicacion)
            self.assertIn('margin', explicacion)

    def test_el_codigo_original_decodificaba_dos_veces(self):
        datos = self.imagenes['png_gris']

        with mock.patch.object(Image, 'open', wraps=Image.open) as abrir:
            entrada_original(datos)
            calidad_original(datos)

        self.assertEqual(2, abrir.call_count)

    def test_las_probabilidades_son_las_mismas_que_con_el_flujo_original(self):
        for nombre, datos in self.imagenes.items():
            with self.subTest(nombre):
                tensor = TRANSFORM(entrada_original(datos)).unsqueeze(0)
                with torch.no_grad():
                    esperadas = torch.sigmoid(self.modelo(tensor))[0].numpy()

                resultado = predictor.predict(datos, nombre + '.png')

                for indice, clase in enumerate(CLASSES):
                    self.assertEqual(round(float(esperadas[indice]), 4), resultado['predictions'][clase]['probability'])

    def test_un_dicom_no_se_decodifica_con_pillow_ni_trae_calidad_de_imagen(self):
        datos = dicom_pequeno()

        with mock.patch.object(Image, 'open', wraps=Image.open) as abrir:
            resultado = predictor.predict(datos, 'radio.dcm')

        self.assertEqual(0, abrir.call_count)
        self.assertEqual('dicom', resultado['file_type'])
        self.assertIn('dicom_metadata', resultado)
        self.assertNotIn('image_quality', resultado)
        self.assertTrue(resultado['original_data_url'].startswith('data:image/jpeg;base64,'))

    def test_una_imagen_invalida_sigue_lanzando_un_error(self):
        with self.assertRaises(Exception):
            predictor.predict(b'esto no es una imagen', 'radio.png')


if __name__ == '__main__':
    unittest.main()
