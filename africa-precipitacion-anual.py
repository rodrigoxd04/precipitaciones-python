import ee, requests
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# ============ CONFIGURACIÓN ============
INICIO  = '2025-01-01'
FIN     = '2026-01-01'     # el final es exclusivo (año completo = lluvia anual)
VMAX    = 2500             # mm para llegar al color más intenso (con 3 meses usa ~800)
RELIEVE = True             # sombreado de montañas (SRTM)
DIM     = 2200             # ancho de la imagen en píxeles
# =======================================

# 1. Países de África: GAUL, quedándonos con los que tienen su centroide dentro de un polígono
#    que cubre África (excluye Europa y Arabia)
poligono_africa = ee.Geometry.Polygon([[
    [-26, 38], [34, 38], [34, 28], [36, 23], [44, 14],
    [53, 12], [53, -37], [-26, -37]]], 'EPSG:4326', False)

def marcar(f):
    c = f.geometry().centroid(1000)
    return f.set('en_africa', poligono_africa.contains(c, 1000))

africa = (ee.FeatureCollection('FAO/GAUL/2015/level0')
          .map(marcar)
          .filter(ee.Filter.eq('en_africa', True)))
print('Países encontrados:', africa.size().getInfo())

region = ee.Geometry.Rectangle([-26, -37, 53, 38], 'EPSG:4326', False)

# 2. Precipitación acumulada (CHIRPS Pentad, mm)
lluvia = (ee.ImageCollection('UCSB-CHG/CHIRPS/PENTAD')
          .filterDate(INICIO, FIN)
          .select('precipitation')
          .sum()
          .clip(africa))

# 3. Colores: de arena (seco) a violeta (muy lluvioso)
paleta = ['#efe3b0', '#c9dd9a', '#7fcdaa', '#35b0b5', '#2c7fc0', '#3d4fb5', '#6a2f9e', '#9b1f7a']
imagen = lluvia.visualize(min=0, max=VMAX, palette=paleta)

if RELIEVE:
    sombra = (ee.Terrain.hillshade(ee.Image('USGS/SRTMGL1_003').multiply(4))
              .divide(255).multiply(0.55).add(0.45))
    imagen = imagen.multiply(sombra).toByte()

# Fronteras tenues entre países
bordes = (ee.Image().byte().paint(africa, 0, 1)
          .visualize(palette=['#ffffff'], opacity=0.25))
imagen = ee.ImageCollection([imagen, bordes]).mosaic()

# 4. Descargar la imagen (no se guarda en disco)
url = imagen.getThumbURL({'region': region, 'dimensions': DIM,
                          'crs': 'EPSG:4326', 'format': 'png'})
r = requests.get(url, timeout=900)
if 'image' not in r.headers.get('Content-Type', ''):
    raise RuntimeError('Earth Engine respondió: ' + r.text[:600])
img = Image.open(BytesIO(r.content))

# 5. Figura
ancho, alto = img.size
fondo = '#060608'
fig = plt.figure(figsize=(11, 11 * alto / ancho), facecolor=fondo)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(img)
ax.axis('off')

# Título abajo a la izquierda (sobre el Atlántico)
fig.text(0.04, 0.215, 'África', color='white', fontsize=54,
         family='serif', fontweight='bold', va='bottom')
fig.text(0.04, 0.175, 'Precipitación acumulada anual', color='#dddddd',
         fontsize=17, family='serif', va='top')

# Leyenda horizontal debajo del título
cax = fig.add_axes([0.04, 0.095, 0.30, 0.014])
cmap = LinearSegmentedColormap.from_list('lluvia', paleta)
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, VMAX), cmap=cmap),
                  cax=cax, orientation='horizontal')
cb.set_ticks([0, 500, 1000, 1500, 2000, VMAX])
cb.ax.tick_params(colors='white', labelsize=10, length=0, pad=5)
cb.outline.set_visible(False)
cb.set_label('milímetros (mm)', color='white', fontsize=11, labelpad=5)

fig.text(0.04, 0.025, f'{INICIO[:4]} • CHIRPS Pentad / Earth Engine • SRTM DEM',
         color='#aaaaaa', fontsize=10, ha='left')

plt.show()
