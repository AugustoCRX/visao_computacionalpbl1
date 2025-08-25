import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.segmentation import slic

# Carregar a imagem
caminho_imagem = r"G:\Meu Drive\UNDB\visao_computacional\pbl1\imagem_com_marca_dagua.jpg"
imagem = cv2.imread(caminho_imagem)
imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

print("ETAPA 1: Aplicando filtro HSV para a seleção inicial...")
imagem_hsv = cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2HSV)
#limite inferior do hue
lower_bound_hsv = np.array([0, 0, 140])
#limite superior do hue
upper_bound_hsv = np.array([179, 45, 230])
mascara_hsv_inicial = cv2.inRange(imagem_hsv, lower_bound_hsv, upper_bound_hsv)
resultado_etapa1 = cv2.bitwise_and(imagem_rgb, imagem_rgb, mask=mascara_hsv_inicial)
print("ETAPA 1 Concluída.")

print("\nETAPA 2: Refinando o resultado com Superpixel...")
segmentos_slic = slic(resultado_etapa1, n_segments=500, compactness=10, sigma=1, start_label=1)
mascara_superpixel = np.zeros(imagem_rgb.shape[:2], dtype=bool)
brilho_minimo = 80
brilho_maximo = 200
variacao_cor_maxima = 20

for label in np.unique(segmentos_slic):
    mascara_segmento = (segmentos_slic == label)
    pixels_na_mascara = resultado_etapa1[mascara_segmento]
    if np.all(pixels_na_mascara == 0): continue
    cor_media = pixels_na_mascara.mean(axis=0)
    brilho_medio = cor_media.mean()
    variacao_cor = cor_media.std()
    if (brilho_medio > brilho_minimo and brilho_medio < brilho_maximo) and (variacao_cor < variacao_cor_maxima):
        mascara_superpixel[mascara_segmento] = True
resultado_etapa2_visual = np.zeros_like(imagem_rgb)
resultado_etapa2_visual[mascara_superpixel] = imagem_rgb[mascara_superpixel]
marcara_superpixel = cv2.medianBlur(mascara_superpixel.astype(np.float32), 5)
mascara_superpixel = cv2.equalizeHist(marcara_superpixel.astype(np.uint8))
print("ETAPA 2 Concluída.")

print("\nETAPA 3: Refinando com filtro de forma (Solidez e Hierarquia)...")
mascara_para_contornos = mascara_superpixel.astype(np.uint8) * 255

contornos, hierarchy = cv2.findContours(mascara_para_contornos, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

mascara_final_forma = np.zeros_like(mascara_para_contornos)
solidez_minima = 0.7

for i, contorno in enumerate(contornos):
    area = cv2.contourArea(contorno)
    if area > 120:
        hull = cv2.convexHull(contorno)
        area_hull = cv2.contourArea(hull)
        if area_hull > 0:
            solidez = float(area) / area_hull
            if solidez > solidez_minima:
                if hierarchy[0][i][3] == -1:
                    cv2.drawContours(mascara_final_forma, [contorno], -1, 255, -1) 
                else:
                    cv2.drawContours(mascara_final_forma, [contorno], -1, 0, -1) 

resultado_final = cv2.bitwise_and(imagem_rgb, imagem_rgb, mask=mascara_final_forma)
print("ETAPA 3 Concluída.")

original_img = ''.join([caminho_imagem.split(".")[0] + "_original", '.png'])
print(original_img)
original_img = cv2.imread(original_img)
original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)


plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(original_img)
plt.title("1. Imagem Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(imagem_rgb)
plt.title("2. Imagem Original Modificada")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(resultado_etapa1)
plt.title("3. Pós-Filtro HSV")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(resultado_etapa2_visual)
plt.title("4. Pós-Superpixel (Antes do Filtro de Forma)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(resultado_final)
plt.title("5. Resultado Final Corrigido (com Buracos)")
plt.axis('off')
plt.tight_layout()
plt.show()