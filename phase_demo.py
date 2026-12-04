"""Фазовая демодуляция. Запуск: python phase_demo.py"""
from pathlib import Path
import numpy as np
from scipy.signal import hilbert
import matplotlib.pyplot as plt

fc = 100_000_000
fs = 8 * fc
fm = 1000
beta = 3  # пиковое отклонение фазы, рад
N = fs // fm  # один период модуляции, шаг FFT = fm
n = np.arange(N)
t_ms = n * (1000 / fs)
phi = beta * np.sin(2 * np.pi * n / N)
# Опора повторяется каждые 8 отсчётов: не накапливаем большую фазу.
c = np.exp(2j * np.pi * np.arange(8) / 8)[n % 8]
x = (c * np.exp(1j * phi)).real

# 1. I/Q: идеальный ФНЧ для периодической записи (без задержки).
Z = np.fft.fft(2 * x * c.conj())
f_abs = np.minimum(n, N - n) * (fs / N)
iq = {b: np.angle(np.fft.ifft(Z * (f_abs <= b * 1000))) for b in (1, 5, 15)}

# 2. Аналитический сигнал по Гильберту; затем снять несущую.
h = np.angle(hilbert(x) * c.conj())

# 3. Нисходящие пересечения нуля. d — дробная часть номера отсчёта.
i = np.flatnonzero((x[:-1] > 0) & (x[1:] <= 0))
d = x[i] / (x[i] - x[i + 1])
u = i + d
# При нисходящем переходе полная фаза равна pi/2 по модулю 2*pi.
p_zero = np.angle(np.exp(1j * (np.pi / 2 - 2 * np.pi * ((i % 8) + d) / 8)))
e_zero = p_zero - beta * np.sin(2 * np.pi * fm * u / fs)


print(f"{'Метод':<20} {'СКО, рад':>14} {'Макс. |e|, рад':>16}")
errors = {f'I/Q, {b} кГц': v - phi for b, v in iq.items()}
errors.update({'Гильберт': h - phi, 'Пересечения нуля': e_zero})
for label, e in errors.items():
    print(f'{label:<20} {np.sqrt(np.mean(e**2)):14.6g} {np.max(np.abs(e)):16.6g}')

fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
s = slice(None, None, 400)  # прореживаем только при рисовании
for v, style, label in [(phi, '-', 'Исходная фаза'), (iq[1], '-', 'I/Q, 1 кГц'), (iq[15], '--', 'I/Q, 15 кГц')]:
    a.plot(t_ms[s], v[s], style, label=label)
a.set(title='Восстановление фазы', ylabel='Фаза, рад')
b.plot(u[::100] * (1000 / fs), 1000 * e_zero[::100], label='Пересечения нуля')
b.plot(t_ms[s], 1000 * (iq[5][s] - phi[s]), label='I/Q, 5 кГц')
b.set(title='Восстановленная фаза минус исходная', xlabel='Время, мс', ylabel='Ошибка, мрад')
for ax in (a, b):
    ax.grid(alpha=0.25)
    ax.legend()
fig.suptitle('Несущая 100 МГц • фазовая модуляция 1 кГц, ±1,5 рад')
out = Path.cwd() / 'phase_100MHz.png'
fig.savefig(out, dpi=200)
print(f'График сохранён: {out}')
plt.show()
