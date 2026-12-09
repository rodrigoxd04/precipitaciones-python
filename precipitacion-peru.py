import ee
import requests
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# 1. Límites de Perú
peru = (ee.FeatureCollection("FAO/GAUL/2015/level0")
        .filter(ee.Filter.eq("ADM0_NAME", "Peru")))
region = peru.geometry().bounds()

# 2. Precipitación acumulada (bicubic suaviza los píxeles de ~5 km de CHIRPS)
lluvia = (ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
          .filterDate('2024-01-01', '2024-04-01')   # el fin es exclusivo: incluye el 31 de marzo
          .select('precipitation')
          .map(lambda img: img.resample('bicubic'))
          .sum()
          .clip(peru))

# 3. Visualización + relieve SRTM (hillshade) para dar textura como en la imagen 1
paleta = ['#ffffcc', '#a1dab4', '#41b6c4', '#2c7fb8', '#253494', '#081d58']
vis = {'min': 0, 'max': 1000, 'palette': paleta}

rgb = lluvia.visualize(**vis)
dem = ee.Image('USGS/SRTMGL1_003')
relieve = ee.Terrain.hillshade(dem.multiply(2))        # exagera el relieve x2
sombra = relieve.divide(255).multiply(0.6).add(0.4)    # rango 0.4 - 1.0
final = rgb.multiply(sombra).toByte().clip(peru)

# 4. Descargar la imagen en alta resolución
url = final.getThumbURL({'region': region, 'dimensions': 2000, 'format': 'png'})
img = Image.open(BytesIO(requests.get(url).content))

# 5. Figura estilo "mapa de póster"
fondo = '#050505'
fig = plt.figure(figsize=(8, 11), facecolor=fondo)

ax = fig.add_axes([0, 0, 1, 0.93])
ax.imshow(img)
ax.axis('off')

# Título grande, centrado arriba
fig.text(0.5, 0.955, 'Perú - Precipitación Acumulada',
         color='white', fontsize=26, fontweight='bold', ha='center', va='center')

# Barra de color horizontal dentro del mapa (zona vacía de la derecha)
cax = fig.add_axes([0.62, 0.55, 0.30, 0.022])
cmap = LinearSegmentedColormap.from_list('lluvia', paleta)
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1000), cmap=cmap),
                  cax=cax, orientation='horizontal')
cb.set_ticks([0, 250, 500, 750, 1000])
cb.ax.tick_params(colors='white', labelsize=11, length=3)
cb.outline.set_visible(False)
cb.set_label('precipitación acumulada (mm)', color='white', fontsize=12)

# Créditos abajo a la izquierda
fig.text(0.02, 0.015, 'Ene - Mar 2024 • CHIRPS / Earth Engine • SRTM DEM',
         color='#cccccc', fontsize=10, ha='left')

plt.savefig('peru_precipitacion.png', dpi=200, facecolor=fondo, bbox_inches=None)
plt.show()
