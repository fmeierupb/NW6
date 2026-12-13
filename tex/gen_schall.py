#!/usr/bin/env python3
# Bilder für Blatt und Einführung "Wie entsteht Schall?".
# Quelle ist bilder/quelle.png: ein Bild mit allen Strichzeichnungen. Daraus werden die einzelnen Zeichnungen
# ausgeschnitten und als Vektorlinien nachgezogen (scharf im Druck und am Board).
# Tisch und Lineal werden hier selbst gezeichnet, aus der Quelle kommen dafür nur die Hände.
# Aufruf: python3 gen_schall.py   (braucht opencv-python, numpy, potracer, cairosvg)
# Schreibt bilder/*.pdf für ab-schall.tex und den Datenblock in ../schall.html.
import os, re, json, math
import cv2, numpy as np, potrace, cairosvg

HIER = os.path.dirname(os.path.abspath(__file__))
Q = cv2.imread(os.path.join(HIER, 'bilder', 'quelle.png'), cv2.IMREAD_GRAYSCALE)
S = 3            # Vergrößerung vor dem Nachziehen
DUNKEL = 140     # Grauwert, unter dem ein Pixel als Strich zählt

def gross(r):
    x0, y0, x1, y1 = r
    return cv2.resize(Q[y0:y1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)

def spur(maske, dx=0.0, dy=0.0):
    """Umriss einer Maske (True = Fläche) als SVG-Pfad in Pixeln der Quelle, verschoben um (dx, dy)."""
    if not maske.any(): return ''
    pfad = potrace.Bitmap(~maske).trace(turdsize=6, alphamax=1.0, opticurve=True, opttolerance=0.2)
    f = lambda p: f'{p.x / S + dx:.1f},{p.y / S + dy:.1f}'
    teile = []
    for kurve in pfad:
        d = ['M' + f(kurve.start_point)]
        for s in kurve:
            d.append('L' + f(s.c) + 'L' + f(s.end_point) if s.is_corner else 'C' + f(s.c1) + ' ' + f(s.c2) + ' ' + f(s.end_point))
        teile.append(''.join(d) + 'Z')
    return ''.join(teile)

def raster(r, loeschen=()):
    """Striche aus dem Rechteck r als Maske, auf ihren Inhalt beschnitten. loeschen: Rechtecke, die leer werden."""
    x0, y0, x1, y1 = r
    big = gross(r)
    dunkel = big < DUNKEL
    for (a, b, c, d) in loeschen:
        dunkel[(b - y0) * S:(d - y0) * S, (a - x0) * S:(c - x0) * S] = False
    ys, xs = np.where(dunkel)
    m = 4 * S
    ya, yb, xa, xb = max(ys.min() - m, 0), ys.max() + m + 1, max(xs.min() - m, 0), xs.max() + m + 1
    return dunkel[ya:yb, xa:xb]

def als_bild(dunkel):
    return {'w': round(dunkel.shape[1] / S, 1), 'h': round(dunkel.shape[0] / S, 1), 'linien': spur(dunkel)}

def zeichnung(r, loeschen=()):
    """Ganze Zeichnung aus dem Rechteck r, auf ihren Inhalt beschnitten."""
    return als_bild(raster(r, loeschen))

# Die folgenden Helfer rechnen in den Maßen der beschnittenen Zeichnung (so wie sie in der Einführung liegt).
def flut(dunkel, saat, schluss=()):
    """Fläche um den Punkt saat, begrenzt von den Strichen. schluss: Hilfslinien, die Lücken in den Strichen schließen."""
    zu = dunkel.astype(np.uint8).copy()
    P = lambda p: (int(round(p[0] * S)), int(round(p[1] * S)))
    for p, q in schluss: cv2.line(zu, P(p), P(q), 1, 3)
    n, lab = cv2.connectedComponents((1 - zu).astype(np.uint8), connectivity=4)
    px, py = P(saat)
    assert lab[py, px] != 0, f'Saatpunkt {saat} liegt auf einem Strich'
    f = lab == lab[py, px]
    assert not (f[0].any() or f[-1].any() or f[:, 0].any() or f[:, -1].any()), f'Fläche um {saat} läuft aus'
    return f

def ellipse(form, cx, cy, rx, ry):
    yy, xx = np.mgrid[0:form[0], 0:form[1]] / S
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1

def vieleck(form, punkte):
    m = np.zeros(form, np.uint8)
    cv2.fillPoly(m, [np.array([[round(x * S), round(y * S)] for x, y in punkte], np.int32)], 1)
    return m > 0

def figur(r, schluss, saat, abstand=3.8):
    """Eine Hand oder ein Finger aus dem Rechteck r, freigestellt.
    schluss: Hilfslinien, die offene Enden (Arm) schließen. saat: Punkte im Inneren.
    Liefert die Striche und die Fläche dahinter. Mit der Fläche verdeckt die Figur, was unter ihr liegt."""
    x0, y0, x1, y1 = r
    big = gross(r)
    dunkel = big < DUNKEL
    zu = dunkel.astype(np.uint8)
    P = lambda p: (int(round((p[0] - x0) * S)), int(round((p[1] - y0) * S)))
    for p, q in schluss: cv2.line(zu, P(p), P(q), 1, 3)
    n, lab = cv2.connectedComponents((1 - zu).astype(np.uint8), connectivity=4)
    innen = np.zeros(dunkel.shape, bool)
    for s in saat:
        px, py = P(s)
        assert lab[py, px] != 0, f'Saatpunkt {s} liegt auf einem Strich'
        innen |= lab == lab[py, px]
    k = int(round(abstand * S))
    nah = cv2.dilate(innen.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    haut = innen | (dunkel & nah)
    # Löcher (Fingernägel) gehören dazu
    ff = np.pad(haut.astype(np.uint8), 1)
    cv2.floodFill(ff, None, (0, 0), 2)
    haut = ff[1:-1, 1:-1] != 2
    linien = dunkel & haut
    # Fläche einen Hauch kleiner als der Umriss, damit außen kein heller Saum steht
    flaeche = cv2.erode(haut.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return {'w': x1 - x0, 'h': y1 - y0, 'linien': spur(linien), 'haut': spur(flaeche)}

# ---------- Ausschnitte aus der Quelle ----------
B = {
    'summen':       zeichnung((24, 2, 334, 336)),
    'gitarre':      zeichnung((775, 335, 1164, 655)),
    'trommel':      zeichnung((1175, 342, 1524, 634)),
    'lautsprecher': zeichnung((73, 668, 312, 967)),
    'singen':       zeichnung((382, 652, 795, 1004)),
    'profil':       zeichnung((829, 648, 1139, 1011)),
    'glocke':       zeichnung((1219, 658, 1484, 966)),
    # Gummiband: nur die Fingerspitzen mit dem Band
    'gummi-locker': zeichnung((15, 390, 376, 472)),
    'gummi-straff': zeichnung((374, 335, 775, 476)),
    # Die flache Hand, die das Lineal auf den Tisch drückt, und die Hand mit dem Zeigefinger
    'hand-flach':   figur((404, 44, 612, 184), [((432, 52), (412, 102))], [(500, 135)]),
    'hand-zeige':   figur((1384, 44, 1524, 196), [((1500, 50), (1518, 83))], [(1450, 100), (1437, 142), (1487, 121)]),
    # Für die Einführung: der summende Junge ohne die Schallbögen am Mund (die kommen dort erst beim Antippen),
    # und die Fingerspitzen ohne Gummiband (das Band schwingt dort selbst)
    'summen-still': zeichnung((24, 2, 334, 336), loeschen=[(280, 130, 320, 198)]),
    'finger-locker': figur((84, 396, 304, 474), [], [(109, 451), (273, 451), (113, 421), (268, 420)]),
    'finger-straff': figur((414, 402, 738, 476), [], [(440, 453), (710, 453), (440, 422), (710, 423)]),
}

# ---------- Was in der Einführung selbst schwingt ----------
# Trommel: die Fläche des Fells, begrenzt vom Spannreifen und den Schlägeln. Hinten ist der Reifen an den Schlägeln offen.
_tr = raster((1175, 342, 1524, 634))
FELL = flut(_tr, (160, 128), [((87, 95), (118, 88)), ((192, 87), (222, 93))])
# Lautsprecher: Membran und Kalotte liegen innerhalb der Sicke. Ihre Striche werden vom Gehäuse getrennt, damit sie sich
# bewegen können. MEMBRAN ist ihre Mitte, die Ellipse liegt in der Lücke zwischen Sicke und Membranrand.
MEMBRAN = (106.0, 124.2)
_ls = raster((73, 668, 312, 967))
_innen = ellipse(_ls.shape, *MEMBRAN, 81.5, 85.5)
assert not (_ls & (cv2.dilate(_innen.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~_innen).any(), 'Ellipse schneidet Striche'
def _membranflaeche():
    zu = (_ls | ~_innen).astype(np.uint8)
    n, lab = cv2.connectedComponents((1 - zu).astype(np.uint8), connectivity=4)
    ring = lab == lab[int(124.2 * S), int(27 * S)]          # die Lücke zwischen Sicke und Membranrand
    return _innen & ~ring
# Gitarre: Schallloch, Griffbrett und Saiten kommen heraus. Die Einführung zeichnet sie selbst, damit die Saiten schwingen.
# Griffbrett: Ecken am Schallloch oben, am Sattel oben, am Sattel unten, am Schallloch unten. Steg: rechte Außenkante.
GIT = {'loch': (147.5, 149.0, 30.0), 'brett': [(160, 120.5), (289.5, 39.5), (300, 59.5), (180, 147)],
       'steg': [(80, 171.5), (98.3, 198)], 'sattel': [(290.7, 42.5), (299.3, 57.5)]}
def _rand(p, q, a):                     # die Strecke p-q um a nach links (in Laufrichtung) versetzt
    dx, dy = q[0] - p[0], q[1] - p[1]; l = math.hypot(dx, dy)
    return (p[0] + a * dy / l, p[1] - a * dx / l), (q[0] + a * dy / l, q[1] - a * dx / l)
_gi = raster((775, 335, 1164, 655))
_b = GIT['brett']
# Rand um das Griffbrett, der mit herauskommt. Am Sattel oben breiter: Dort liegt der Strich der Vorlage weiter außen.
_o1 = _rand(_b[0], _b[1], 2.4)[0]; _o2 = _rand(_b[0], _b[1], 5.0)[1]; _u1, _u2 = _rand(_b[2], _b[3], 2.4)
_weg = (vieleck(_gi.shape, [_o1, _o2, _u1, _u2]) | ellipse(_gi.shape, GIT['loch'][0], GIT['loch'][1], 32, 32)
        | vieleck(_gi.shape, [(78.8, 167), (100.3, 199), (133, 178), (119, 145)]))
TEILE = {
    'fell': spur(cv2.erode(FELL.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0),
    'membran': spur(_ls & _innen),
    'membranflaeche': spur(_membranflaeche()),
}
B['gitarre-leer'] = als_bild(_gi & ~_weg)
B['ls-kasten'] = als_bild(_ls & ~_innen)

# ---------- Tisch und Lineal ----------
# Alle Maße in Pixeln der Quelle, damit die flache Hand an ihrem Platz bleibt (ihr Ausschnitt beginnt bei HAND).
HAND = (404, 44)
YF, YN, YU = 154.0, 177.0, 181.0     # Lineal: hintere Kante, vordere Kante, Unterkante (Dicke)
XP = 614.0                           # Tischkante: ab hier steht das Lineal über
LANG = 330.0                         # Länge des Lineals
TEIL = 11.0                          # Abstand der Teilstriche
TISCH = [                            # Linienzüge des Tisches
    [(330, 218), (492, 218), (602, 181)],          # Platte: vordere und rechte Kante, sie verschwindet unter dem Lineal
    [(330, 248), (492, 248), (625, 203.3), (625, 181)],
    [(492, 218), (492, 318)],                      # Ecke und vorderes Bein
    [(466, 248), (466, 318)],
    [(596, 213), (596, 318)],                      # hinteres Bein
    [(617, 206), (617, 318)],
]
HOLZ = [                             # Flächen, die in der Einführung holzfarben werden: Zargen und Beine
    [(330, 218), (492, 218), (492, 248), (330, 248)],
    [(492, 218), (625, 173.3), (625, 203.3), (492, 248)],
    [(466, 248), (492, 248), (492, 318), (466, 318)],
    [(596, 213), (617, 206), (617, 318), (596, 318)],
]
STRICH = 2.6                         # Strichstärke wie in der Quelle

def lineal(ueber, d=0.0, n=12):
    """Lineal mit Überstand ueber, am freien Ende um d nach unten gebogen (d < 0: nach oben).
    Liefert Umriss, vordere Kante und Teilstriche als Punktlisten. Der Teil auf dem Tisch bleibt gerade,
    das freie Ende biegt sich wie eine Blattfeder: Mittellinie (XP + l*t, yc + d*t²)."""
    xl = XP + ueber - LANG
    l = ueber / (1 + 2 / 3 * (d / ueber) ** 2)       # gebogen reicht das Ende etwas weniger weit
    yc = (YF + YN) / 2
    def pkt(t, o):                                    # Punkt bei t, um o quer zur Mittellinie versetzt (o > 0: nach unten)
        tx, ty = l, 2 * d * t
        b = math.hypot(tx, ty)
        return (XP + l * t - o * ty / b, yc + d * t * t + o * tx / b)
    ts = [i / n for i in range(n + 1)]
    oben = [(xl, YF)] + [pkt(t, YF - yc) for t in ts]
    unten = [(xl, YU)] + [pkt(t, YU - yc) for t in ts]
    kante = [(xl, YN)] + [pkt(t, YN - yc) for t in ts]
    striche = []
    k = 1
    while k * TEIL < LANG - 3:
        x = xl + k * TEIL
        lg = 9.0 if k % 5 == 0 else 5.0
        if x <= XP: striche.append([(x, YF), (x, YF + lg)])
        else:
            t = (x - XP) / ueber
            striche.append([pkt(t, YF - yc), pkt(t, YF - yc + lg)])
        k += 1
    return {'umriss': oben + unten[::-1], 'kante': kante, 'striche': striche, 'pkt': pkt}

def d_zug(p, zu=False): return 'M' + 'L'.join(f'{x:.1f},{y:.1f}' for x, y in p) + ('Z' if zu else '')

def szene(ueber, d=0.0, geist=(), finger=False, pfeil=0, rahmen=None):
    """Bild vom Lineal an der Tischkante als SVG. geist: Auslenkungen, die gestrichelt dazukommen.
    finger: der Zeigefinger drückt das Ende herunter. pfeil: Länge des Pfeils nach unten (0: keiner).
    rahmen: (x0, y0, x1, y1) des Ausschnitts."""
    st = f'fill="none" stroke="#000" stroke-width="{STRICH}" stroke-linecap="round" stroke-linejoin="round"'
    s = ''
    for z in TISCH: s += f'<path {st} d="{d_zug(z)}"/>'
    for g in geist:
        s += f'<path fill="none" stroke="#000" stroke-width="1.5" stroke-dasharray="6 4.5" stroke-linejoin="round" d="{d_zug(lineal(ueber, g)["umriss"][1:-1], True)}"/>'
    L = lineal(ueber, d)
    s += f'<path fill="#fff" stroke="#000" stroke-width="{STRICH}" stroke-linejoin="round" d="{d_zug(L["umriss"], True)}"/>'
    s += f'<path fill="none" stroke="#000" stroke-width="1.3" d="{d_zug(L["kante"])}"/>'
    s += f'<path fill="none" stroke="#000" stroke-width="1.3" stroke-linecap="round" d="{"".join(d_zug(z) for z in L["striche"])}"/>'
    def hand(name, x, y):
        b = B[name]
        return f'<g transform="translate({x:.1f},{y:.1f})"><path fill="#fff" d="{b["haut"]}"/><path fill="#000" fill-rule="evenodd" d="{b["linien"]}"/></g>'
    s += hand('hand-flach', *HAND)
    if finger:
        tx, ty = L['pkt'](0.955, -5)
        s += hand('hand-zeige', tx - 15, ty - 134)
    if pfeil:
        ex, ey = L['pkt'](0.93, YU - (YF + YN) / 2)
        s += f'<path {st} d="M{ex:.1f},{ey + 12:.1f}v{pfeil:.1f}"/><path fill="#000" d="M{ex:.1f},{ey + 26 + pfeil:.1f}l-8,-16h16Z"/>'
    x0, y0, x1, y1 = rahmen or (330, 46, 840, 322)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1 - x0} {y1 - y0}" width="{x1 - x0}" height="{y1 - y0}">{s}</svg>'

def svg_zeichnung(b):
    haut = f'<path fill="#fff" d="{b["haut"]}"/>' if b.get('haut') else ''
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {b["w"]} {b["h"]}" width="{b["w"]}" height="{b["h"]}">'
            f'{haut}<path fill="#000" fill-rule="evenodd" d="{b["linien"]}"/></svg>')

# Gummiband um zwei Fingerspitzen wie in der Einführung (gummi() in schall.html): Fingerspitzen aus der Quelle,
# das Band selbst gezeichnet. w: (x links, x rechts, y), dort läuft das Band außen um die Finger.
# hinten, vorn: Durchhang der beiden Stränge, dicke: Strichstärke. Der hintere Strang liegt hinter den Fingern.
GUMMI = {
    'locker': {'k': 'finger-locker', 'w': (19, 198, 46), 'hinten': 1, 'vorn': 11, 'dicke': 6.5},
    'straff': {'k': 'finger-straff', 'w': (15, 307, 29), 'hinten': -1, 'vorn': 2, 'dicke': 3.6},
}

def gummi(o, rahmen):
    b, (xa, xb, yy) = B[o['k']], o['w']
    strang = lambda h: (f'<path fill="none" stroke="#000" stroke-width="{o["dicke"]}" stroke-linecap="round" '
                        f'd="M{xa},{yy} Q{(xa + xb) / 2:.1f},{yy + 2 * h:.1f} {xb},{yy}"/>')
    x0, y0, x1, y1 = rahmen
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1 - x0} {y1 - y0}" width="{x1 - x0}" height="{y1 - y0}">'
            f'{strang(o["hinten"])}<path fill="#fff" d="{b["haut"]}"/><path fill="#000" fill-rule="evenodd" d="{b["linien"]}"/>'
            f'{strang(o["vorn"])}</svg>')

# Bilder für das Blatt. Lineal lang: 215 Überstand, kurz: 70. Beim Drücken: Ende wenig oder weit nach unten gebogen.
BLATT = {
    'summen': svg_zeichnung(B['summen']), 'gitarre': svg_zeichnung(B['gitarre']), 'trommel': svg_zeichnung(B['trommel']),
    'lautsprecher': svg_zeichnung(B['lautsprecher']), 'singen': svg_zeichnung(B['singen']), 'glocke': svg_zeichnung(B['glocke']),
    'gummi-locker': gummi(GUMMI['locker'], (0, 8, 214, 78)), 'gummi-straff': gummi(GUMMI['straff'], (5, 5, 317, 74)),
    'lineal-wenig': szene(215, d=12, finger=True, pfeil=8, rahmen=(425, 30, 965, 302)),
    'lineal-weit': szene(215, d=40, finger=True, pfeil=30, rahmen=(425, 30, 965, 302)),
    'lineal-lang': szene(215, geist=(-30, 30), rahmen=(330, 46, 840, 302)),
    'lineal-kurz': szene(70, geist=(-12, 12), rahmen=(330, 46, 840, 302)),
}
# Was die Einführung braucht: Zeichnungen und die Maße von Tisch und Lineal
EINF = ['summen-still', 'gitarre-leer', 'trommel', 'ls-kasten', 'profil', 'hand-flach', 'hand-zeige', 'finger-locker', 'finger-straff']

def js_block():
    z = ['// BILDDATEN-ANFANG: erzeugt von tex/gen_schall.py aus tex/bilder/quelle.png, nicht von Hand ändern',
         '// Strichzeichnungen: [Breite, Höhe, Striche, Fläche dahinter (nur bei Händen und Fingern)]', 'const BILD = {']
    z += [f"  '{k}': [{B[k]['w']}, {B[k]['h']}, '{B[k]['linien']}', '{B[k].get('haut', '')}']," for k in EINF]
    z += ['};', '// Teile, die selbst schwingen, in den Maßen ihrer Zeichnung: Fläche des Trommelfells, Striche und Fläche der Membran',
          'const TEILE = {'] + [f"  '{k}': '{v}'," for k, v in TEILE.items()]
    z += ['};', '// Gitarre: Schallloch [x, y, r], Ecken des Griffbretts, Enden der äußeren Saiten an Steg und Sattel. MEMBRAN: Mitte der Membran',
          'const GIT = ' + json.dumps(GIT) + ', MEMBRAN = ' + json.dumps(MEMBRAN) + ';']
    z += ['// Tisch und Lineal in den Maßen der Quelle: Die flache Hand liegt bei HAND, die Tischkante bei XP.',
          'const SZ = ' + json.dumps({'HAND': HAND, 'YF': YF, 'YN': YN, 'YU': YU, 'XP': XP, 'LANG': LANG, 'TEIL': TEIL,
                                      'TISCH': TISCH, 'HOLZ': HOLZ}) + ';', '// BILDDATEN-ENDE']
    return '\n'.join(z)

if __name__ == '__main__':
    for name, svg in BLATT.items():
        cairosvg.svg2pdf(bytestring=svg.encode(), write_to=os.path.join(HIER, 'bilder', name + '.pdf'))
    seite = os.path.join(HIER, '..', 'schall.html')
    html = open(seite, encoding='utf-8').read()
    neu, n = re.subn(r'// BILDDATEN-ANFANG.*?// BILDDATEN-ENDE', lambda m: js_block(), html, flags=re.S)
    assert n == 1, 'Datenblock in schall.html nicht gefunden'
    open(seite, 'w', encoding='utf-8').write(neu)
    print('Bilder:', ', '.join(BLATT), '| Datenblock:', len(js_block()), 'Zeichen')
