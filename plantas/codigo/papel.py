# Manchas de papel claro que van detrás de cada planta en modo oscuro. Uso: python papel.py <carpeta de salida>
# ac_base.py debe estar al lado.
import os, sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ac_base.py')).read())
N = 460; R = N / 2
for i in range(4):
    s = C(N, N, False, 90 + i)
    x = np.abs(s.X - R) / R; y = np.abs(s.Y - R) / R
    q = (x**3.2 + y**3.2)**(1 / 3.2)                       # casi un cuadrado de esquinas muy redondas
    q = q + .035 * s.fbm(1.7, 14, 801, 200) + .016 * s.fbm(1.6, 4, 802, 40)
    m = ss(.925, .895, q)
    vel = ss(.985, .93, q) * .34                           # segunda aguada, más ancha y transparente
    borde = m * np.clip(1 - G(m, 5), 0, 1) * 2
    s.c = np.ones_like(s.c) * s.pap
    s.glaze(np.clip(.030 + .026 * s.n2 + .022 * s.paper, 0, 1), 'och')
    s.glaze(.30 * borde * (.7 + .4 * np.clip(s.n2, -1, 1)), 'och')
    s.glaze(.9 * (1 - m), 'och')                           # el halo queda ocre, no gris
    a = np.clip(np.maximum(m, vel), 0, 1)
    Image.fromarray((np.dstack([np.clip(s.c, 0, 1), a]) * 255 + .5).astype(np.uint8), 'RGBA').save(f'{OUT}/papel-{i+1}.webp', quality=60, method=6, alpha_quality=80)
