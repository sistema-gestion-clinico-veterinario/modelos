import threading

_lector = None
_cerrojo = threading.Lock()


def obtener_lector():
    global _lector
    with _cerrojo:
        if _lector is None:
            import easyocr
            _lector = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)
        return _lector
