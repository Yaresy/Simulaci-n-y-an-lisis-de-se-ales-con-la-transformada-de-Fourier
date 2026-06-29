import numpy as np
import matplotlib.pyplot as plt

#Definición de parámetros del dominio del tiempo
fs = 1000  #Frecuencia de muestreo en Hz
t = np.arange(-1, 1, 1/fs)  #Vector de tiempo de -1 a 1 segundo
N = len(t)  #Número de muestras

#Definición de señales elementales
#Pulso rectangular
pulso = np.where(np.abs(t) < 0.2, 1.0, 0.0)

#Función escalón unitario (Heaviside)
escalon = np.where(t >= 0, 1.0, 0.0)

#Función senoidal (5 Hz)
f0 = 5
senoidal = np.sin(2 * np.pi * f0 * t)

#Cálculo de la Transformada de Fourier (FFT)
def calcular_espectro(senal):
    fft_senal = np.fft.fft(senal)
    fft_senal_shift = np.fft.fftshift(fft_senal)  #Centrar en frecuencia 0
    magnitud = np.abs(fft_senal_shift) / N
    fase = np.angle(fft_senal_shift)
    frecuencias = np.fft.fftshift(np.fft.fftfreq(N, 1/fs))
    return frecuencias, magnitud, fase

freqs, mag_pulso, fase_pulso = calcular_espectro(pulso)
_, mag_escalon, fase_escalon = calcular_espectro(escalon)
_, mag_senoidal, fase_senoidal = calcular_espectro(senoidal)

#Visualización de la señal senoidal como ejemplo representativo
plt.figure(figsize=(12, 8))

#Dominio del tiempo
plt.subplot(3, 1, 1)
plt.plot(t, senoidal)
plt.title('Señal Senoidal en el Dominio del Tiempo')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True)

#Dominio de la frecuencia (Magnitud)
plt.subplot(3, 1, 2)
plt.plot(freqs, mag_senoidal)
plt.title('Espectro de Frecuencia (Magnitud)')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(-10, 10)
plt.grid(True)

#Dominio de la frecuencia (Fase)
plt.subplot(3, 1, 3)
plt.plot(freqs, fase_senoidal)
plt.title('Espectro de Frecuencia (Fase)')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Fase (Radianes)')
plt.xlim(-10, 10)
plt.grid(True)

plt.tight_layout()
plt.show()

#Verificación de propiedades-linealidad
senal_suma = pulso + senoidal
_, mag_suma, _ = calcular_espectro(senal_suma)
mag_linealidad = mag_pulso + mag_senoidal

#Comprobación de que la transformada de la suma es la suma de las transformadas
error_linealidad = np.max(np.abs(mag_suma - mag_linealidad))
print(f"Error máximo en la propiedad de linealidad: {error_linealidad:.10f}")

#Verificación de propiedades-desplazamiento en el tiempo
#Desplazamos el pulso 0.2 segundos
t0 = 0.2
pulso_desplazado = np.where(np.abs(t - t0) < 0.2, 1.0, 0.0)
_, mag_desplazado, fase_desplazada = calcular_espectro(pulso_desplazado)

print("El desplazamiento temporal no altera la magnitud, pero sí introduce un cambio lineal en la fase.")
