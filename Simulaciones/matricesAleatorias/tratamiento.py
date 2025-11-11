import numpy as np 

class Tratamiento:
    def __init__(self,beta ,datos ,nvals,Nsamp=None):
        self.beta = beta
        self.datos = datos
        self.nvals = nvals
        self.Nsamp = Nsamp


class Matriz(Tratamiento):
    def __init__(self,tratamiento):
        super().__init__(tratamiento.beta,tratamiento.datos,tratamiento.nvals,tratamiento.Nsamp)
        if self.beta < 3:
            pass
        else:
            self.datos = self.datos[::2]

    def Arreglo_R(self):
        num = self.datos[1:-1] - self.datos[2:]
        dem = self.datos[:-2] - self.datos[1:-1]
        return num / dem
    def Arreglo_S(self,m):
        evals = self.datos[m:-m]
        dom = np.linspace(m,evals.size+m,evals.size)
        espaciamientos = np.diff(evals)
        delta = espaciamientos.mean()
        s = espaciamientos / delta
        return s, dom, evals


class Ensamble(Tratamiento):
    def __init__(self,tratamiento,evalssamp):
        super().__init__(tratamiento.beta,tratamiento.datos,tratamiento.nvals,tratamiento.Nsamp)
        self.evalssamp = evalssamp
        if self.beta < 3:
            pass
        else:
            evalstmp = []
            for i in range(int(self.Nsamp/self.nvals)):
                n = self.evalssamp*2
                evsamp = self.datos[0+i*n:n+i*n:2]
                evalstmp.append(evsamp)
            self.datos = np.concatenate(evalstmp)
        
    def Arreglo_R_Ens(self):
        r = []
        for i in range(int(self.Nsamp/self.nvals)):
            EvalsSamp = self.datos[0+i*self.evalssamp:self.evalssamp + i*self.evalssamp]
            num = EvalsSamp[1:-1] - EvalsSamp[2:]
            den = EvalsSamp[:-2] - EvalsSamp[1:-1]
            rsamp = num/den
            r.append(rsamp)
        return np.concatenate(r)
    
    def Arreglo_S_Ens(self,m):
        s = []
        for i in range(int(self.Nsamp/self.nvals)):
            EvalSamp = self.datos[0+i*self.evalssamp:self.evalssamp + i*self.evalssamp]
            EvalSampLin = EvalSamp[m:-m]
            Espaciamientos = np.diff(EvalSampLin)
            delta = Espaciamientos.mean()
            Ssamp = Espaciamientos/delta
            s.append(Ssamp)
        return np.concatenate(s)
        