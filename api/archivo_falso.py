class ArchivoFalso:
    def __init__(self, nombre, contenido=b'contenido', declarar_tamano=False):
        self.filename = nombre
        self._contenido = contenido
        self._posicion = 0
        self.size = len(contenido) if declarar_tamano else None
        self.lecturas = 0

    async def read(self, tamano=-1):
        self.lecturas += 1
        if tamano is None or tamano < 0:
            fin = len(self._contenido)
        else:
            fin = min(self._posicion + tamano, len(self._contenido))
        trozo = self._contenido[self._posicion:fin]
        self._posicion = fin
        return trozo
