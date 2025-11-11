import numpy as np

class Tratamiento:
    """Clase base para almacenar los datos y parámetros del tratamiento."""
    def __init__(self, beta, datos, nvals, Nsamp=None):
        self.beta = beta
        self.datos = np.asarray(datos) # Aseguramos que los datos sean un array de NumPy
        self.nvals = nvals
        self.Nsamp = Nsamp

class Matriz(Tratamiento):
    """
    Representa una matriz individual. Modifica los datos si beta es alto.
    """
    def __init__(self, tratamiento):
        # CORREGIDO: Se pasa 'Nsamp' y se corrige el typo.
        super().__init__(tratamiento.beta, tratamiento.datos, tratamiento.nvals, tratamiento.Nsamp)
        
        if self.beta >= 3:
            self.datos = self.datos[::2]

    # MEJORA: Se convierte en un método estático para ser reutilizable.
    @staticmethod
    def _calcular_r(datos_array):
        """Función auxiliar para calcular el arreglo R en un único array."""
        num = datos_array[1:-1] - datos_array[2:]
        dem = datos_array[:-2] - datos_array[1:-1]
        # Evitar división por cero, devolviendo NaN si el denominador es 0
        return np.divide(num, dem, out=np.full_like(num, np.nan, dtype=float), where=dem!=0)

    def Arreglo_R(self):
        """Calcula el arreglo R para los datos de esta matriz."""
        return self._calcular_r(self.datos)
        
    def Arreglo_S(self, m):
        """Calcula los espaciamientos normalizados 's'."""
        evals = self.datos[m:-m]
        # MEJORA: Usar np.arange es más directo para secuencias enteras
        dom = np.arange(m, evals.size + m) 
        espaciamientos = np.diff(evals)
        delta = espaciamientos.mean()
        s = espaciamientos / delta
        return s, dom, evals

class Ensamble(Tratamiento):
    """
    Representa un ensamble de múltiples muestras.
    Aplica lógica de reducción y cálculos de forma vectorizada.
    """
    def __init__(self, tratamiento, evalssamp):
        # CORREGIDO: Typo en 'tratamiento'.
        super().__init__(tratamiento.beta, tratamiento.datos, tratamiento.nvals, tratamiento.Nsamp)
        self.evalssamp = evalssamp
        
        if self.beta >= 3:
            # MEJORA: Operación vectorizada para reducir los datos, más eficiente.
            num_samples = self.datos.size // (self.evalssamp * 2)
            # Tomamos chunks de tamaño (evalssamp*2) y los subsampleamos con paso 2
            datos_por_muestra = self.datos.reshape(num_samples, self.evalssamp * 2)
            self.datos = datos_por_muestra[:, ::2].flatten()

    def Arreglo_R_Ens(self):
        """Calcula el arreglo R para todas las muestras de forma vectorizada."""
        # MEJORA: Vectorización completa sin bucles
        # 1. Reorganizamos los datos en una matriz 2D (cada fila es una muestra)
        muestras = self.datos.reshape(-1, self.evalssamp)
        # 2. Aplicamos el cálculo de R a cada fila (axis=1)
        num = muestras[:, 1:-1] - muestras[:, 2:]
        den = muestras[:, :-2] - muestras[:, 1:-1]
        # 3. Aplanamos el resultado para tener un único arreglo
        rsamp = np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den!=0)
        return rsamp.flatten()
        
    def Arreglo_S_Ens(self, m):
        """Calcula los espaciamientos 's' para todas las muestras de forma vectorizada."""
        # MEJORA: Vectorización completa sin bucles
        # 1. Reorganizamos en una matriz 2D
        muestras = self.datos.reshape(-1, self.evalssamp)
        # 2. Recortamos cada muestra
        muestras_recortadas = muestras[:, m:-m]
        # 3. Calculamos espaciamientos para cada muestra (fila)
        espaciamientos = np.diff(muestras_recortadas, axis=1)
        # 4. Calculamos el promedio delta para cada muestra
        deltas = espaciamientos.mean(axis=1, keepdims=True)
        # 5. Normalizamos y aplanamos el resultado
        Ssamp = espaciamientos / deltas
        return Ssamp.flatten()