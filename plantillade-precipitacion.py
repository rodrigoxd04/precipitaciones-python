import ee, requests, unicodedata
import numpy as np
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# ============ CONFIGURACIÓN ============
LUGARES        = ['Piura']          # un departamento, varios ['Cusco','Puno'], o [] para todo Perú
LISTAR_NOMBRES = False              # True = imprime los nombres disponibles y se detiene
INICIO, FIN    = '2025-01-01', '2026-01-01'   # año completo (FIN es exclusivo)
FUENTE_LLUVIA  = 'chirps'           # 'chirps' (~5 km, más nítido) | 'era5' (~11 km, sin franjas en la Amazonía)
MODO_LIVIANO   = True               # solo CHIRPS: True = suma y luego suaviza (menos memoria) | False = suaviza cada imagen
VMAX           = 4000               # None = automático; o un número en mm (ej. 4000)
RELIEVE        = True               # sombreado de montañas (SRTM)
RELLENAR_COSTA = False              # True solo para Callao y lugares costeros o muy pequeños
LIMPIAR_FRAGMENTOS = True           # quita pedazos lejanos erróneos de los datos
MAX_GAP        = 0.5                # grados (~55 km): distancia máxima para considerar un pedazo "cercano"
PUNTOS_REFERENCIA = {               # lugar: (lon, lat) del pedazo BUENO que se debe conservar
    'Callao': (-77.15, -11.95),
}
DIM            = 2000               # tamaño de la imagen en píxeles (si da error, baja solo hasta 2 veces)
# =======================================

PAIS = 'Peru'

def norm(s):
    s = unicodedata.normalize('NFD', str(s))
    return ''.join(c for c in s if unicodedata.category(c) != 'Mn').lower().strip()

def resolver(pedidos, disponibles):
    mapa = {norm(d): d for d in disponibles}
    salida = []
    for p in pedidos:
        k = norm(p)
        if k in mapa:
            salida.append(mapa[k]); continue
        cand = [d for n, d in mapa.items() if k in n]
        if len(cand) == 1:
            salida.append(cand[0]); continue
        if len(cand) > 1:
            raise ValueError(f"'{p}' es ambiguo. Coincide con: {cand}")
        raise ValueError(f"No encontré '{p}'. Opciones: {sorted(disponibles)}")
    return salida

# ---------- Limpieza de fragmentos lejanos ----------
def aplanar(g):
    t = g['type']
    if t == 'Polygon':
        return [g['coordinates']]
    if t == 'MultiPolygon':
        return g['coordinates']
    if t == 'GeometryCollection':
        return [p for s in g['geometries'] for p in aplanar(s)]
    return []

def km2(anillo):
    a = np.array(anillo)
    x, y = a[:, 0], a[:, 1]
    deg2 = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return deg2 * 111.32 * 110.57 * np.cos(np.radians(y.mean()))

def bbox(anillo):
    a = np.array(anillo)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()

def dist_bbox(b1, b2):
    dx = max(b1[0] - b2[2], b2[0] - b1[2], 0)
    dy = max(b1[1] - b2[3], b2[1] - b1[3], 0)
    return (dx * dx + dy * dy) ** 0.5

def dist_punto(b, p):
    return dist_bbox(b, (p[0], p[1], p[0], p[1]))

def limpiar(fc_original, max_gap):
    nuevas = []
    for f in fc_original.getInfo()['features']:
        nombre = f['properties']['ADM1_NAME']
        polis = aplanar(f['geometry'])
        if len(polis) > 1:
            bbs = [bbox(p[0]) for p in polis]
            ars = [km2(p[0]) for p in polis]
            padre = list(range(len(polis)))
            def raiz(i):
                while padre[i] != i:
                    padre[i] = padre[padre[i]]
                    i = padre[i]
                return i
            for i in range(len(polis)):
                for j in range(i + 1, len(polis)):
                    if dist_bbox(bbs[i], bbs[j]) <= max_gap:
                        padre[raiz(i)] = raiz(j)
            grupos = {}
            for i in range(len(polis)):
                grupos.setdefault(raiz(i), []).append(i)
            ref = PUNTOS_REFERENCIA.get(nombre)
            if ref:
                mejor = min(grupos, key=lambda k: min(dist_punto(bbs[i], ref) for i in grupos[k]))
            else:
                mejor = max(grupos, key=lambda k: sum(ars[i] for i in grupos[k]))
            for k, idx in grupos.items():
                if k != mejor:
                    cx = np.mean([(bbs[i][0] + bbs[i][2]) / 2 for i in idx])
                    cy = np.mean([(bbs[i][1] + bbs[i][3]) / 2 for i in idx])
                    print(f"  Descartado de {nombre}: {len(idx)} pedazo(s) en ({cx:.2f}, {cy:.2f}), "
                          f"~{sum(ars[i] for i in idx):,.1f} km²")
            polis = [polis[i] for i in grupos[mejor]]
        nuevas.append(ee.Feature(ee.Geometry.MultiPolygon(polis, 'EPSG:4326', False),
                                 {'ADM1_NAME': nombre}))
    return ee.FeatureCollection(nuevas)

# 1. Departamentos
deps = (ee.FeatureCollection('FAO/GAUL/2015/level1')
        .filter(ee.Filter.eq('ADM0_NAME', PAIS)))
disponibles = deps.aggregate_array('ADM1_NAME').getInfo()

if LISTAR_NOMBRES:
    print('Departamentos de Perú:')
    for n in sorted(disponibles):
        print('  -', n)
    raise SystemExit('Lista impresa. Pon LISTAR_NOMBRES = False y elige tus lugares.')

elegidos = resolver(LUGARES, disponibles) if LUGARES else []
fc = deps.filter(ee.Filter.inList('ADM1_NAME', elegidos)) if elegidos else deps

# Limpiar ANTES de simplificar (solo si elegiste lugares concretos)
if LIMPIAR_FRAGMENTOS and elegidos:
    fc = limpiar(fc, MAX_GAP)

area = (fc.map(lambda f: f.set('a', f.geometry().area(1000)))
        .aggregate_sum('a').getInfo())
pequeno = area < 3e9                      # menos de 3 000 km²
fc = fc.map(lambda f: f.simplify(100 if pequeno else 500))
ESC = 500 if pequeno else 5566            # escala para estadísticas (metros)
print(f'Área aproximada: {area / 1e6:,.0f} km²' + ('  (lugar pequeño)' if pequeno else ''))

region = fc.geometry().bounds(100)
mascara = ee.Image().byte().paint(fc, 1)

# 2. Precipitación acumulada (mm)
def rellenar(img, proy):
    for _ in range(3):
        img = img.unmask(img.focalMean(1.5, 'circle', 'pixels')).reproject(proy)
    return img

if FUENTE_LLUVIA == 'chirps':
    col = (ee.ImageCollection('UCSB-CHG/CHIRPS/PENTAD')
           .filterDate(INICIO, FIN).select('precipitation'))
    nombre_fuente = 'CHIRPS Pentad'
    if RELLENAR_COSTA or MODO_LIVIANO:
        # Suma primero en la grilla original y suaviza una sola vez
        proy = col.first().projection()
        lluvia = col.sum().setDefaultProjection(proy).reproject(proy)
        if RELLENAR_COSTA:
            lluvia = rellenar(lluvia, proy)
        lluvia = lluvia.resample('bicubic')
    else:
        # Procesamiento original: suaviza cada imagen antes de sumar (más pesado)
        lluvia = col.map(lambda i: i.resample('bicubic')).sum()
elif FUENTE_LLUVIA == 'era5':
    col = (ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
           .filterDate(INICIO, FIN).select('total_precipitation_sum'))
    nombre_fuente = 'ERA5-Land'
    proy = col.first().projection()
    lluvia = col.sum().multiply(1000).setDefaultProjection(proy).reproject(proy)   # metros -> mm
    if RELLENAR_COSTA:
        lluvia = rellenar(lluvia, proy)
    lluvia = lluvia.resample('bilinear')
else:
    raise ValueError("FUENTE_LLUVIA debe ser 'chirps' o 'era5'")

lluvia = lluvia.updateMask(mascara)
base = lluvia.rename('p')

# 3. Estadísticas: promedio y escala automática (las claves del resultado son solo 'p')
def reducir(img, reductor):
    return img.reduceRegion(reductor, region, ESC, bestEffort=True,
                            maxPixels=1e9, tileScale=4).getInfo()

def primer_valor(d):
    for k, v in d.items():
        if v is not None:
            return v
    return None

promedio = p98 = None
try:
    promedio = primer_valor(reducir(base, ee.Reducer.mean()))
    p98 = primer_valor(reducir(base, ee.Reducer.percentile([98])))
except Exception as e:
    print('No pude calcular promedio/escala:', str(e)[:150])
if promedio is None:
    print('AVISO: no hay datos de lluvia dentro de este territorio.')
if p98 is None and promedio is not None:
    try:
        p98 = primer_valor(reducir(base, ee.Reducer.max()))      # respaldo: usa el máximo
    except Exception:
        p98 = promedio * 2

if VMAX is not None:
    vmax = VMAX
elif p98:
    paso = 100 if p98 > 300 else 10
    vmax = max(int(np.ceil(p98 / paso) * paso), 10)
else:
    vmax = 2000
    print('No pude calcular la escala automática; uso 0 a 2000 mm.')
print(f'Fuente: {nombre_fuente} | liviano: {MODO_LIVIANO} | relleno de costa: {RELLENAR_COSTA} | escala: 0 a {vmax} mm')

# 4. Colores + relieve + bordes
paleta = ['#ffffcc', '#a1dab4', '#41b6c4', '#2c7fb8', '#253494', '#081d58']
vis = lluvia.visualize(min=0, max=vmax, palette=paleta)
if RELIEVE:
    srtm = ee.Image('USGS/SRTMGL1_003').select('elevation')
    sombra = ee.Terrain.hillshade(srtm.multiply(2)).divide(255).multiply(0.55).add(0.45)
    vis = vis.multiply(sombra).toByte()
bordes = (ee.Image().byte().paint(fc, 0, 1)
          .visualize(palette=['#ffffff'], opacity=0.8 if pequeno else 0.45))
imagen = ee.ImageCollection([vis, bordes]).mosaic()

# 5. Descargar la imagen (no se guarda en disco); si falta memoria, reintenta más pequeña
img = None
for dim in [DIM, int(DIM * 0.7), int(DIM * 0.5)]:
    url = imagen.getThumbURL({'region': region, 'dimensions': dim,
                              'crs': 'EPSG:4326', 'format': 'png'})
    r = requests.get(url, timeout=900)
    if 'image' in r.headers.get('Content-Type', ''):
        img = Image.open(BytesIO(r.content))
        if dim != DIM:
            print(f'Listo con DIM = {dim} (el tamaño pedido era demasiado pesado).')
        break
    print(f'Con DIM = {dim}, Earth Engine respondió:', r.text[:200].replace('\n', ' '))
if img is None:
    raise RuntimeError('No se pudo generar la imagen. Prueba RELIEVE = False o FUENTE_LLUVIA = "era5".')

# 6. Tipografía manuscrita (si falla, usa serif)
fuente = 'serif'
try:
    rf = requests.get('https://github.com/google/fonts/raw/main/ofl/almendra/Almendra-Regular.ttf', timeout=10)
    rf.raise_for_status()
    with open('Almendra.ttf', 'wb') as f:
        f.write(rf.content)
    fm.fontManager.addfont('Almendra.ttf')
    fuente = fm.FontProperties(fname='Almendra.ttf').get_name()
except Exception:
    pass

# 7. Figura (el tamaño se adapta a la forma del lugar)
fondo = '#050505'
ancho, alto = img.size
W = 10.0
mapw = W - 0.8
maph = mapw * alto / ancho
H = maph + 2.8                      # 1.5 in abajo (leyenda) + 1.3 in arriba (título)

fig = plt.figure(figsize=(W, H), facecolor=fondo)
ax = fig.add_axes([0.4 / W, 1.5 / H, mapw / W, maph / H])
ax.imshow(img)
ax.axis('off')

lugar = ', '.join(elegidos) if elegidos else 'Perú'
if len(elegidos) > 3:
    lugar = f'{len(elegidos)} departamentos'
fig.text(0.5, (H - 0.5) / H, f'{lugar} - Precipitación Acumulada', color='white',
         fontsize=max(12, min(26, 1100 / (len(lugar) + 25))), fontweight='bold',
         ha='center', va='center', family=fuente)
if promedio is not None:
    fig.text(0.5, (H - 0.95) / H, f'Promedio del territorio: {promedio:,.0f} mm',
             color='#bbbbbb', fontsize=13, ha='center', va='center', family=fuente)

# Leyenda horizontal
cax = fig.add_axes([0.4 / W, 0.75 / H, min(4.5, mapw * 0.5) / W, 0.14 / H])
cmap = LinearSegmentedColormap.from_list('lluvia', paleta)
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap=cmap),
                  cax=cax, orientation='horizontal')
ticks = np.linspace(0, vmax, 5)
cb.set_ticks(ticks)
cb.set_ticklabels([f'{t:,.0f}' if vmax >= 20 else f'{t:.1f}' for t in ticks])
cb.ax.tick_params(colors='white', labelsize=11, length=0, pad=5)
cb.outline.set_visible(False)
cb.ax.set_title('Precipitación acumulada (mm)', color='white', fontsize=13,
                loc='left', pad=8, family=fuente)

fig.text(0.4 / W, 0.25 / H, f'{INICIO} a {FIN} • {nombre_fuente} / Earth Engine • SRTM DEM',
         color='#aaaaaa', fontsize=9, ha='left')

plt.show()
