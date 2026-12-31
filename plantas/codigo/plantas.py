# Plantas de la cocina costeña en acuarela. Uso: python plantas.py [carpeta]
# Usa el mismo motor que celestes.py: ac_base.py debe estar al lado.
import numpy as np, sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ac_base.py')).read())
from scipy.ndimage import gaussian_filter, map_coordinates

N = 420; R = N / 2
SS = 2                                   # se dibuja al doble y se reduce: bordes sin escalones

# Verdes que faltaban en las dos paletas. P multiplica sobre papel claro; D pinta opaco sobre papel oscuro.
C.P = dict(C.P, ver=(.42, .63, .27), vero=(.17, .38, .26), tie=(.62, .45, .30), verc=(.72, .82, .38))
C.D = dict(C.D, ver=(.52, .80, .40), vero=(.26, .56, .40), tie=(.70, .54, .36), verc=(.78, .88, .48))


def new(dark, seed):
    s = C(N, N, dark, seed)
    s.x = (s.X - R) / R; s.y = (s.Y - R) / R
    s.r = np.hypot(s.x, s.y); s.t = np.arctan2(s.y, s.x)
    # campos de desplazamiento: le quitan al contorno el filo de la geometría
    s.wx = s.fbm(1.7, 10, 701, 110); s.wy = s.fbm(1.7, 10, 702, 110)
    s.wx2 = s.fbm(1.9, 5, 703, 26); s.wy2 = s.fbm(1.9, 5, 704, 26)
    s.grain = np.clip(.5 + .5 * s.paper, 0, 1.4)
    # sobre papel oscuro la pintura es opaca: se baja la carga para que las capas
    # se sigan viendo unas a través de otras, como en el papel claro
    s.kd = .58 if dark else 1.0
    return s


def draw(fn):
    """Una máscara 0..1 dibujada con PIL al doble de tamaño."""
    im = Image.new('L', (N * SS, N * SS)); d = ImageDraw.Draw(im)
    fn(d)
    return np.asarray(im.resize((N, N), Image.BOX), np.float32) / 255


def warp(s, m, a=3.0, b=1.0):
    """Mueve la máscara con el ruido del papel: el borde deja de ser el polígono."""
    m = gaussian_filter(m, .6)
    return map_coordinates(m, [s.Y + a * s.wy + b * s.wy2, s.X + a * s.wx + b * s.wx2],
                           order=1, mode='nearest')


def rim(m, q=3.0):
    return G(np.clip(m - gaussian_filter(m, q), 0, 1), .8) * 1.9


def wash(s, m, c='ver', k=1.0, edge='vero', ke=1.05, bleed=None, kb=.30, w=3.0):
    """Aguada: cuerpo granulado, una segunda tinta que sangra y pigmento varado en el borde."""
    m = np.clip(warp(s, m, w), 0, 1)
    body = m * (.60 + .13 * np.clip(s.n2, -1.4, 1.4) + .13 * s.grain)
    s.glaze(k * s.kd * body, c)
    if bleed:                                     # la tinta no se reparte pareja: se acumula de un lado
        p = np.clip(.45 + .75 * s.n1, 0, 1.3) * np.clip(.3 + .9 * ss(-.2, 1.1, s.n2), 0, 1.3)
        s.glaze(k * kb * m * p * (.5 if s.dark else 1.0), bleed)
    s.glaze(ke * (.75 if s.dark else 1.0) * rim(m) * (.55 + .70 * ss(-1.1, 1.0, s.n3)), edge)
    return m


# ---------------------------------------------------------------- formas

def leaf_pts(cx, cy, L, W, ang, a=.55, b=.80, bend=.20, asim=.14, lob=0., serr=0., dientes=14, n=180):
    """Contorno de una hoja. lob>0 abre el seno de una hoja acorazonada."""
    t = np.linspace(1e-3, 1 - 1e-3, n)
    w = W * (t ** a) * ((1 - t) ** b)
    w = w / w.max() * W
    if serr:                                        # borde aserrado
        w = w * (1 + serr * (np.abs(np.sin(t * np.pi * dientes)) - .5))
    u = t * L - lob * L * np.exp(-(t / .24) ** 2)   # la base retrocede: dos lóbulos
    v = bend * L * t ** 2
    ca, sa = np.cos(ang), np.sin(ang)
    pts = []
    for sgn in (1, -1):
        seq = range(n) if sgn > 0 else range(n - 1, -1, -1)
        f = 1 + sgn * asim                         # un lado más ancho que el otro
        for i in seq:
            px, py = u[i], v[i] + sgn * w[i] * f
            pts.append((cx + (px * ca - py * sa) * SS, cy + (px * sa + py * ca) * SS))
    return pts


def leaf(s, cx, cy, L, W, ang, a=.55, b=.80, bend=.20, k=1.0, c='ver',
         veins=3, asim=.14, bleed='och', lob=0., serr=0., dientes=14):
    m = wash(s, draw(lambda d: d.polygon(leaf_pts(cx * SS, cy * SS, L, W, ang, a, b, bend,
                                                  asim, lob, serr, dientes), fill=255)),
             c, k, bleed=bleed, kb=.26)
    if veins:
        ca, sa = np.cos(ang), np.sin(ang)
        def P(px, py):
            return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
        def vein(d):
            d.line([P(t * L, bend * L * t ** 2) for t in np.linspace(.02, .94, 30)],
                   fill=255, width=max(1, int(1.1 * SS)))
            for t in np.linspace(.20, .78, veins):
                ww = W * (t ** a) * ((1 - t) ** b) / ((.5 ** a) * (.5 ** b)) * .5
                for sgn in (1, -1):
                    d.line([P(t * L, bend * L * t ** 2),
                            P(t * L + L * .15, bend * L * t ** 2 + sgn * ww * .85)],
                           fill=150, width=max(1, int(.8 * SS)))
        s.glaze(.42 * (1.5 if s.dark else 1.0) * np.clip(warp(s, draw(vein), 1.2, .4), 0, 1) * m * (.8 + .4 * s.n3), 'vero')


def stem(s, pts, w=4.0, k=1.0, c='vero', taper=True):
    """Tallo: no una línea, sino una pincelada que adelgaza."""
    pts = [(p[0] * SS, p[1] * SS) for p in pts]
    t = np.linspace(0, 1, 60)
    P = np.array(pts, np.float32)
    idx = np.linspace(0, len(P) - 1, 60)
    xs = np.interp(idx, np.arange(len(P)), P[:, 0])
    ys = np.interp(idx, np.arange(len(P)), P[:, 1])
    def shape(d):
        for i in range(59):
            ww = w * SS * ((1 - .40 * t[i]) if taper else 1)
            d.line([(xs[i], ys[i]), (xs[i + 1], ys[i + 1])], fill=255, width=max(1, int(ww)))
            d.ellipse([xs[i] - ww / 2, ys[i] - ww / 2, xs[i] + ww / 2, ys[i] + ww / 2], fill=255)
    wash(s, draw(shape), c, k, edge='vero', ke=.55, w=1.8)


def berry(s, x, y, r, c='crim', k=1.0, shine=True, seed=0):
    """Fruto redondo: aguada, pigmento varado abajo y un brillo levantado, fuera de centro."""
    g = np.random.default_rng(seed + int(x) * 7 + int(y))
    q = np.hypot(s.X - x, s.Y - y) + .9 * s.n3 + .5 * s.n2
    m = ss(r + 1.0, r - 1.1, q)
    e = np.clip(m - G(m, 2.0), 0, 1) * 2.2
    lit = ((s.X - x) * -.5 + (s.Y - y) * -.62) / max(r, 1e-6)
    s.glaze(k * s.kd * (m * (.46 + .42 * ss(-.5, 1.2, lit)) + .60 * e) * (1 - .10 * s.paper), c)
    s.glaze(k * .38 * e * ss(-.25, 1.0, -lit), 'vero')
    if shine and not s.dark:
        ox, oy = r * g.uniform(.22, .40), r * g.uniform(.22, .40)
        mm = np.exp(-((np.hypot(s.X - x + ox, s.Y - y + oy)) / (r * .22)) ** 2) * m
        s.c = s.c * (1 - mm[..., None] * .50) + s.pap * (mm[..., None] * .50)


def pod(s, cx, cy, L, W, ang, bumps=4, k=1.0, c='och', bleed='ver'):
    """Vaina de leguminosa: contorno curvo con los granos marcados."""
    def shape(d):
        t = np.linspace(0, 1, 80)
        ca, sa = np.cos(ang), np.sin(ang)
        def P(px, py):
            return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
        up, dn = [], []
        for tt in t:
            w = W * (.45 + .55 * np.sin(np.pi * tt) ** .5)
            w = w * (1 + .26 * np.sin(tt * bumps * 2 * np.pi - 1.1))
            bend = .22 * L * tt ** 2
            up.append(P(tt * L, bend + w)); dn.append(P(tt * L, bend - w))
        d.polygon(up + dn[::-1], fill=255)
    wash(s, draw(shape), c, k, bleed=bleed, kb=.24)


def spatter(s, n, cx, cy, spread, rad, c, k, seed):
    """Gotas sueltas: pocas, de tamaños muy distintos, nunca una nube pareja."""
    r = np.random.default_rng(seed + s.k)
    def shape(d):
        for _ in range(n):
            a = r.uniform(0, 6.283); q = (abs(r.normal()) ** 1.3) * spread
            x = cx + q * np.cos(a); y = cy + q * np.sin(a)
            p = min(rad * (.35 + .65 * r.pareto(2.8)), rad * 3.4)
            e = r.uniform(.75, 1.3)
            d.ellipse([SS * (x - p * e), SS * (y - p), SS * (x + p * e), SS * (y + p)],
                      fill=int(r.uniform(120, 255)))
    s.glaze(np.clip(warp(s, draw(shape), 1.6, .6), 0, 1) * k * (1.0 + .45 * s.n2), c)


# ---------------------------------------------------------------- plantas

def name(s):
    """Ñame: tubérculo pardo y enredadera de hoja acorazonada."""
    m = draw(lambda d: d.ellipse([SS * 112, SS * 288, SS * 296, SS * 400], fill=255))
    wash(s, m, 'tie', 1.15, edge='ink', ke=.80, bleed='och', kb=.40)
    spatter(s, 18, 204, 344, 40, 1.7, 'ink', .75, 31)
    stem(s, [(206, 330), (198, 268), (216, 198), (198, 126), (212, 56)], 4.2)
    for cx, cy, L, W, a, asi in ((206, 258, 122, 52, -.62, .14), (204, 272, 114, 49, 2.46, -.10),
                                 (214, 172, 104, 44, -1.04, -.13), (204, 184, 98, 41, 1.96, .12),
                                 (210, 94, 86, 36, -.46, .09)):
        leaf(s, cx, cy, L, W, a, a=.26, b=.72, bend=.14, asim=asi, veins=3, lob=.17)


def corozo(s):
    """Corozo: racimo de frutos morados y hoja pinnada de palma."""
    stem(s, [(146, 396), (174, 302), (194, 214), (212, 132)], 5.0, taper=True)
    for side, ang in ((1, -.26), (-1, 3.42)):
        for i, t in enumerate(np.linspace(.06, .96, 9)):
            px = 194 + side * 3; py = 214 - t * 150
            leaf(s, px, py, 74 - 26 * t, 8.5 - 2 * t, ang + side * (-.58 + .38 * t),
                 a=.55, b=1.35, bend=.34, veins=0, asim=.05, k=.92, bleed=None)
    r = np.random.default_rng(9)
    pos = []
    for _ in range(32):
        a = r.uniform(0, 6.283); q = min(abs(r.normal()) ** .85, 1.9) * 34
        pos.append((180 + q * np.cos(a) * 1.15, 302 + q * np.sin(a) * .95, r.uniform(10, 18)))
    for i, (x, y, rr) in enumerate(sorted(pos, key=lambda p: p[1])):
        berry(s, x, y, rr, 'crim', 1.1, seed=i)
    spatter(s, 16, 180, 302, 56, 2.0, 'crim', .85, 17)


def achiote(s):
    """Achiote: cápsulas erizadas abiertas y semillas de color ladrillo."""
    stem(s, [(126, 398), (164, 320), (200, 252), (240, 198)], 4.5)
    for cx, cy, L, W, a, asi in ((166, 318, 116, 48, -2.58, .16), (200, 250, 106, 43, .64, -.14),
                                 (172, 356, 96, 39, 3.48, .12)):
        leaf(s, cx, cy, L, W, a, a=.40, b=.66, bend=.18, asim=asi, veins=3, lob=.05)
    for cx, cy, rr, rot in ((246, 156, 44, -.35), (300, 212, 36, .5), (206, 124, 28, 1.2)):
        def caps(d, cx=cx, cy=cy, rr=rr, rot=rot):
            pts = []
            for th in np.linspace(0, 2 * np.pi, 180):
                k = 1 + .09 * np.cos(th * 7 + rot * 3)
                pts.append((SS * (cx + rr * k * np.cos(th + rot)),
                            SS * (cy + rr * k * np.sin(th + rot) * .80)))
            d.polygon(pts, fill=255)
        def pelo(d, cx=cx, cy=cy, rr=rr, rot=rot):
            g = np.random.default_rng(int(cx))
            for th in np.linspace(0, 2 * np.pi, 30, endpoint=False):
                th = th + g.uniform(-.05, .05); ln = g.uniform(1.16, 1.34)
                d.line([(SS * (cx + rr * .94 * np.cos(th + rot)),
                         SS * (cy + rr * .76 * np.sin(th + rot))),
                        (SS * (cx + rr * ln * np.cos(th + rot)),
                         SS * (cy + rr * ln * .82 * np.sin(th + rot)))],
                       fill=255, width=max(1, int(.9 * SS)))
        s.glaze(.55 * np.clip(warp(s, draw(pelo), 1.2, .4), 0, 1) * (.7 + .5 * s.n3), 'crim')
        wash(s, draw(caps), 'crim', .95, edge='vero', ke=.85, bleed='och', kb=.34)
        r = np.random.default_rng(int(cx))
        for i in range(8):
            berry(s, cx + r.normal() * rr * .34, cy + r.normal() * rr * .26,
                  r.uniform(4.5, 7), 'och', 1.25, shine=False, seed=i)
    spatter(s, 14, 258, 174, 50, 1.8, 'crim', .85, 23)



def finger(s, cx, cy, L, W, ang, curve=.30, k=1.0, c='ver', bleed='yel', punta=.30):
    """Cuerpo alargado y curvo: un dedo de plátano, un ají, una semilla grande."""
    def shape(d):
        ca, sa = np.cos(ang), np.sin(ang)
        def P(px, py):
            return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
        tt = np.linspace(0, 1, 90)
        w = W * (1 - (2 * tt - 1) ** 4) ** .5 * (1 - punta * tt)
        w = np.maximum(w, W * .06)
        v = curve * L * tt ** 2
        up = [P(x * L, vv + ww) for x, vv, ww in zip(tt, v, w)]
        dn = [P(x * L, vv - ww) for x, vv, ww in zip(tt, v, w)]
        d.polygon(up + dn[::-1], fill=255)
    wash(s, draw(shape), c, k, bleed=bleed, kb=.30)


def cone(s, cx, cy, L, W, ang, k=1.0, c='crim', bleed='yel'):
    """Ají: ancho en el pedúnculo, en punta en el otro extremo."""
    def shape(d):
        ca, sa = np.cos(ang), np.sin(ang)
        def P(px, py):
            return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
        tt = np.linspace(0, 1, 90)
        w = W * (tt ** .16) * ((1 - tt) ** .55)
        w = w / w.max() * W * (1 + .14 * np.sin(tt * 9))      # los lóbulos del fruto
        v = .14 * L * tt ** 2
        up = [P(x * L, vv + ww) for x, vv, ww in zip(tt, v, w)]
        dn = [P(x * L, vv - ww) for x, vv, ww in zip(tt, v, w)]
        d.polygon(up + dn[::-1], fill=255)
    wash(s, draw(shape), c, k, bleed=bleed, kb=.34)


def cane(s, pts, w=9.0, nudos=5, c='verc', k=1.0):
    """Caña: un tallo con los nudos marcados."""
    stem(s, pts, w, k, c=c, taper=False)
    P = np.array(pts, np.float32)
    idx = np.linspace(.5, len(P) - 1.5, nudos)
    xs = np.interp(idx, np.arange(len(P)), P[:, 0]); ys = np.interp(idx, np.arange(len(P)), P[:, 1])
    def nodo(d):
        for x, y in zip(xs, ys):
            d.line([(SS * (x - w * .65), SS * y), (SS * (x + w * .65), SS * y)],
                   fill=255, width=max(1, int(1.6 * SS)))
    s.glaze(.85 * np.clip(warp(s, draw(nodo), 1.2, .4), 0, 1), 'vero')


def root(s, cx, cy, L, W, ang, k=1.0, c='tie'):
    """Raíz tuberosa de yuca: huso largo, con la cáscara más oscura."""
    def shape(d):
        ca, sa = np.cos(ang), np.sin(ang)
        def P(px, py):
            return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
        tt = np.linspace(0, 1, 90)
        w = W * np.sin(np.pi * tt ** .78) ** .72 * (1 + .10 * np.sin(tt * 7))
        w = np.maximum(w, W * .05)
        v = .13 * L * tt ** 2
        up = [P(x * L, vv + ww) for x, vv, ww in zip(tt, v, w)]
        dn = [P(x * L, vv - ww) for x, vv, ww in zip(tt, v, w)]
        d.polygon(up + dn[::-1], fill=255)
    wash(s, draw(shape), c, k, edge='ink', ke=.90, bleed='och', kb=.30)


def fruto(s, x, y, r, c='verc', k=1.0, bleed='yel', gajos=0, shine=True, seed=0):
    """Fruto grande y redondo, con su sombra abajo y, si se pide, los gajos marcados."""
    q = np.hypot((s.X - x) * 1.0, (s.Y - y) * 1.06) + 1.4 * s.n3 + .8 * s.n2
    m = ss(r + 1.2, r - 1.4, q)
    e = np.clip(m - G(m, 2.6), 0, 1) * 2.0
    lit = ((s.X - x) * -.5 + (s.Y - y) * -.62) / max(r, 1e-6)
    s.glaze(k * s.kd * (m * (.44 + .40 * ss(-.6, 1.2, lit)) + .55 * e) * (1 - .10 * s.paper), c)
    if bleed:
        s.glaze(k * .26 * m * np.clip(.4 + .8 * s.n1, 0, 1.2) * (.5 if s.dark else 1.), bleed)
    s.glaze(k * .42 * e * ss(-.3, 1.0, -lit), 'vero')
    if gajos:
        def g(d):
            for i in range(gajos):
                a = 2 * np.pi * i / gajos
                d.line([(SS * x, SS * y), (SS * (x + r * np.cos(a)), SS * (y + r * np.sin(a)))],
                       fill=255, width=max(1, int(.9 * SS)))
        s.glaze(.40 * np.clip(warp(s, draw(g), 1.2, .4), 0, 1) * m, 'vero')
    if shine and not s.dark:
        mm = np.exp(-((np.hypot(s.X - x + r * .34, s.Y - y + r * .36)) / (r * .24)) ** 2) * m
        s.c = s.c * (1 - mm[..., None] * .45) + s.pap * (mm[..., None] * .45)


def mazorca(s, cx, cy, L, W, ang, k=1.0):
    """Mazorca: el cuerpo, la retícula de granos y las hojas de la tusa."""
    def shape(d):
        ca, sa = np.cos(ang), np.sin(ang)
        def P(px, py):
            return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
        tt = np.linspace(0, 1, 90)
        w = W * np.sin(np.pi * tt ** .62) ** .5
        w = np.maximum(w, W * .08)
        up = [P(x * L, ww) for x, ww in zip(tt, w)]
        dn = [P(x * L, -ww) for x, ww in zip(tt, w)]
        d.polygon(up + dn[::-1], fill=255)
    m = wash(s, draw(shape), 'yel', k, edge='och', ke=1.0, bleed='och', kb=.30)
    ca, sa = np.cos(ang), np.sin(ang)
    def P(px, py):
        return (cx * SS + (px * ca - py * sa) * SS, cy * SS + (px * sa + py * ca) * SS)
    def granos(d):
        for i, tt in enumerate(np.linspace(.05, .95, 15)):
            w = W * np.sin(np.pi * tt ** .62) ** .5
            for j in np.linspace(-1, 1, 7):
                a, b = W * .22, W * .20
                d.polygon([P(tt * L - a, j * w), P(tt * L, j * w - b),
                           P(tt * L + a, j * w), P(tt * L, j * w + b)],
                          outline=255, width=max(1, int(.8 * SS)))
    s.glaze(.45 * np.clip(warp(s, draw(granos), 1.0, .3), 0, 1) * m, 'och')


# ---------------------------------------------------------------- las dieciséis

def yuca(s):
    """Yuca: la hoja palmada de lóbulos largos y las raíces."""
    stem(s, [(228, 276), (234, 216), (240, 154)], 4.6)
    for i, a in enumerate(np.linspace(-3.00, -.14, 5)):
        d = 24                                   # los lóbulos nacen separados, no de un punto
        leaf(s, 240 + d * np.cos(a), 154 + d * np.sin(a),
             188 - 30 * abs(i - 2), 23, a, a=.70, b=.72, bend=.08,
             asim=.10, veins=2, k=.98)
    root(s, 160, 262, 196, 36, .68)
    root(s, 126, 290, 176, 31, .42)
    root(s, 150, 320, 150, 26, .86, k=.9)


def platano(s):
    """Plátano: la hoja grande, rasgada por el viento, y la mano de dedos."""
    stem(s, [(150, 412), (154, 352), (158, 300)], 11.0, taper=False, c='ver')
    leaf(s, 158, 300, 268, 92, -1.78, a=.26, b=.58, bend=.10, asim=.10,
         veins=11, serr=.20, dientes=7, k=.95)
    leaf(s, 158, 308, 206, 70, -2.52, a=.28, b=.62, bend=.12, asim=-.12,
         veins=9, serr=.18, dientes=6, k=.9)
    stem(s, [(170, 304), (232, 266), (288, 238)], 4.0, k=.9)
    for i, a in enumerate((1.00, 1.22, 1.44, 1.66, 1.88)):
        finger(s, 288, 238, 146 - 7 * i, 17, a, curve=.26,
               c='verc', bleed='yel', k=1.20)


def coco(s):
    """Coco: las frondas arqueadas y el fruto con sus tres ojos."""
    for side, base in ((1, .22), (-1, 2.92)):
        arc = lambda tt: (206 + side * 178 * tt, 212 - 126 * tt + 92 * tt ** 2)
        stem(s, [arc(tt) for tt in np.linspace(0, 1, 7)], 4.4)
        for tt in np.linspace(.06, .99, 12):
            px, py = arc(tt)
            leaf(s, px, py, 112 - 44 * tt, 10.0, base + side * (.46 + .52 * tt),
                 a=.50, b=1.15, bend=side * .22, veins=0, asim=.05, k=.92, bleed=None)
    fruto(s, 204, 316, 80, 'tie', 1.12, bleed='ink', shine=True)
    for dx, dy in ((-24, -20), (8, -26), (-8, 4)):
        berry(s, 204 + dx, 316 + dy, 10, 'ink', .9, shine=False, seed=int(dx))
    spatter(s, 16, 204, 316, 76, 2.0, 'tie', .7, 51)


def aji(s):
    """Ají dulce: mata baja con frutos de tres colores."""
    stem(s, [(206, 408), (202, 336), (210, 266), (204, 196)], 5.0)
    for cx, cy, L, W, a, asi in ((206, 330, 96, 38, -2.60, .14), (208, 266, 88, 35, .56, -.12),
                                 (206, 206, 74, 29, -.72, .10)):
        leaf(s, cx, cy, L, W, a, a=.42, b=.66, bend=.16, asim=asi, veins=3)
    stem(s, [(204, 312), (156, 290)], 2.8, k=.8)
    stem(s, [(208, 250), (262, 240)], 2.8, k=.8)
    stem(s, [(206, 196), (184, 150)], 2.8, k=.8)
    cone(s, 154, 290, 84, 32, 2.74, c='crim', bleed='yel')
    cone(s, 264, 240, 76, 29, .34, c='och', bleed='yel')
    cone(s, 183, 148, 68, 26, -1.46, c='ver', bleed='yel')


def cebollin(s):
    """Cebollín: el manojo de hojas tubulares saliendo del bulbo."""
    for a, L, dx in ((-1.78, 190, 0), (-1.52, 176, -8), (-2.02, 168, 8),
                     (-1.34, 150, -16), (-2.24, 142, 16), (-1.66, 128, 4)):
        leaf(s, 206 + dx, 322, L, 7.5, a, a=.22, b=.92, bend=.28, veins=1,
             asim=.06, k=.95, bleed=None)
    def bulbo(d):
        d.ellipse([SS * 186, SS * 306, SS * 228, SS * 384], fill=255)
    wash(s, draw(bulbo), 'verc', .85, edge='vero', ke=.9, bleed='yel', kb=.30)
    stem(s, [(206, 380), (202, 404)], 3.0, k=.6, c='tie')


def cimarron(s):
    """Cilantro cimarrón: la roseta de hojas aserradas, vista desde arriba."""
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 7, endpoint=False)):
        leaf(s, 210, 210, 150 - 18 * (i % 3), 20, a + .18 * (i % 2),
             a=.40, b=.74, bend=.12, asim=.08, veins=1, serr=.52, dientes=11,
             k=.95, bleed='yel')
    s.glaze(.55 * np.exp(-((np.hypot(s.X - 210, s.Y - 210)) / 26) ** 2), 'vero')


def cana(s):
    """Caña: el tallo con sus nudos y las hojas largas."""
    cane(s, [(128, 410), (152, 320), (178, 228), (204, 136), (230, 46)], 19.0, nudos=6)
    for cx, cy, L, W, a in ((178, 228, 182, 16, -.20), (204, 136, 170, 15, 3.32),
                            (160, 286, 156, 14, .22), (228, 58, 148, 13, -.56),
                            (192, 182, 142, 13, 3.44)):
        leaf(s, cx, cy, L, W, a, a=.22, b=.92, bend=.44, veins=1, asim=.05,
             k=.92, bleed=None)


def guandu(s):
    """Guandú: rama trifoliada y vainas con los granos marcados."""
    stem(s, [(140, 408), (176, 322), (210, 248), (244, 180)], 4.6)
    for bx, by, ang in ((178, 320, -2.5), (212, 248, .62), (246, 182, -1.9)):
        for d in (-.66, 0, .66):
            leaf(s, bx, by, 80, 27, ang + d, a=.46, b=.70, bend=.16, asim=.10, veins=3)
    pod(s, 136, 266, 152, 15, .52, bumps=5, k=1.1, c='verc', bleed='och')
    pod(s, 108, 312, 140, 14, .28, bumps=5, k=1.05, c='yel', bleed='ver')
    pod(s, 124, 356, 124, 13, .08, bumps=4, k=1.0, c='verc', bleed='och')


def maiz(s):
    """Maíz: la mazorca abierta entre las hojas de la tusa."""
    for cx, cy, L, W, a in ((196, 350, 170, 17, -1.86), (214, 350, 158, 16, -1.30),
                            (192, 356, 142, 15, -2.38)):
        leaf(s, cx, cy, L, W, a, a=.24, b=.92, bend=.34, veins=1, asim=.06,
             k=.9, bleed=None)
    mazorca(s, 206, 350, 196, 38, -1.58)
    for cx, cy, L, W, a in ((190, 348, 150, 15, -1.98), (224, 348, 142, 14, -1.18)):
        leaf(s, cx, cy, L, W, a, a=.24, b=.92, bend=.30, veins=1, asim=.06,
             k=.78, bleed=None, c='verc')


def nispero(s):
    """Níspero: el fruto pardo y las hojas lustrosas."""
    stem(s, [(216, 408), (218, 330), (220, 248)], 4.4)
    leaf(s, 220, 248, 140, 42, -2.30, a=.46, b=.60, bend=.14, asim=.12, veins=4)
    leaf(s, 220, 252, 128, 38, .52, a=.46, b=.60, bend=.16, asim=-.10, veins=4)
    leaf(s, 218, 172, 112, 33, -1.02, a=.46, b=.60, bend=.14, asim=.10, veins=4)
    fruto(s, 174, 312, 74, 'tie', 1.12, bleed='och', shine=True)
    spatter(s, 16, 174, 312, 66, 1.8, 'tie', .7, 61)


def guayaba(s):
    """Guayaba: el fruto entero y uno partido, con la pulpa rosada."""
    stem(s, [(216, 404), (212, 338), (214, 282)], 4.0)
    leaf(s, 214, 282, 112, 34, -2.42, a=.48, b=.62, bend=.12, asim=.12, veins=5)
    leaf(s, 214, 286, 104, 32, .46, a=.48, b=.62, bend=.14, asim=-.10, veins=5)
    leaf(s, 212, 214, 92, 28, -1.06, a=.48, b=.62, bend=.12, asim=.10, veins=5)
    fruto(s, 162, 288, 58, 'verc', 1.1, bleed='yel', shine=True)
    fruto(s, 258, 322, 44, 'verc', 1.0, bleed='yel', gajos=0, shine=True)
    s.glaze(.95 * ss(30, 16, np.hypot(s.X - 258, (s.Y - 322) * 1.04)) *
            (.6 + .5 * s.n2), 'crim')                    # la pulpa del partido
    r = np.random.default_rng(3)
    for _ in range(12):
        berry(s, 258 + r.normal() * 11, 322 + r.normal() * 11, 2.6, 'och', 1.0,
              shine=False, seed=7)


def tamarindo(s):
    """Tamarindo: las hojas de folíolos menudos y las vainas pardas."""
    stem(s, [(170, 408), (196, 330), (224, 252), (248, 178)], 4.4)
    for bx, by, ang in ((224, 252, -.22), (248, 178, -.74), (206, 318, .26)):
        stem(s, [(bx, by), (bx + 104 * np.cos(ang), by + 104 * np.sin(ang))], 2.8, k=.85)
        for tt in np.linspace(.10, .98, 11):
            px = bx + 104 * tt * np.cos(ang); py = by + 104 * tt * np.sin(ang)
            for side in (1, -1):
                leaf(s, px, py, 26, 6.6, ang + side * 1.34, a=.46, b=.72, bend=.16,
                     veins=0, asim=.05, k=.95, bleed=None)
    pod(s, 96, 230, 172, 22, .74, bumps=5, k=1.15, c='tie', bleed='ink')
    pod(s, 120, 318, 150, 19, .34, bumps=4, k=1.1, c='tie', bleed='ink')


def mamon(s):
    """Mamón: el racimo de frutos verdes y las hojas de cuatro folíolos."""
    stem(s, [(212, 408), (206, 334), (214, 266), (208, 200)], 4.6)
    for bx, by, ang in ((208, 310, -2.46), (212, 244, .58)):
        stem(s, [(bx, by), (bx + 82 * np.cos(ang), by + 82 * np.sin(ang))], 2.8, k=.85)
        for tt in (.36, .72, 1.0):
            px = bx + 82 * tt * np.cos(ang); py = by + 82 * tt * np.sin(ang)
            for side in ((1, -1) if tt < 1 else (0,)):
                leaf(s, px, py, 62, 22, ang + side * .92, a=.46, b=.70, bend=.16,
                     asim=.10, veins=3)
    r = np.random.default_rng(11)
    pos = [(210 + r.normal() * 26, 142 + r.normal() * 20, r.uniform(24, 33)) for _ in range(5)]
    for i, (x, y, rr) in enumerate(sorted(pos, key=lambda q: q[1])):
        fruto(s, x, y, rr, 'verc', 1.1, bleed='ver', shine=True, seed=i)
    spatter(s, 12, 210, 142, 52, 1.7, 'ver', .7, 71)


OBJ = dict(name=name, yuca=yuca, platano=platano, coco=coco, aji=aji,
           cebollin=cebollin, cimarron=cimarron, achiote=achiote, cana=cana,
           guandu=guandu, maiz=maiz, corozo=corozo, nispero=nispero,
           guayaba=guayaba, tamarindo=tamarindo, mamon=mamon)

from concurrent.futures import ProcessPoolExecutor


def job(a):
    i, n, d = a
    s = new(d, 40 + i)
    OBJ[n](s)
    s.rgba(ss(1.0, .95, s.r)).save(f"{OUT}/{n}{'-oscuro' if d else ''}.webp",
                                   quality=38, method=6, alpha_quality=74)


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as p:
        list(p.map(job, [(i, n, d) for i, n in enumerate(OBJ) for d in (False, True)]))
