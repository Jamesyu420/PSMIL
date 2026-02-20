from utils import Masktumor, MaskTissue
import matplotlib.pyplot as plt
import openslide
import pickle
import numpy as np
import os

OUT_DIR = './predres'
FILENAME = 'test_001'
LEVEL = 7

os.makedirs(OUT_DIR, exist_ok=True)

# load estimated parameters
with open('/workplace/baichen/PSMIL_REVISION/Ours/RealData/para_est_KmeansInsInit.pkl', 'rb') as f:
    est = pickle.load(f)['com10']

# load test slide data 
with open(os.path.join('/workplace/baichen/PSMIL_REVISION/Ours/RealData/testData', FILENAME + '.pkl'), 'rb') as f:
    slide_data = pickle.load(f)

X = slide_data['X']
A = slide_data['A']
Y = int(np.sum(A) > 1)

wsi_path = os.path.join('/database/datasets/CAMELYON16/testing/images', FILENAME + '.tif')
json_path = os.path.join('/mnt/GMM_for_MIL_codes/DataAnalysis_3/data/test/json_annotations', FILENAME + '.json')

slide = openslide.OpenSlide(wsi_path)
w_full, h_full = slide.level_dimensions[LEVEL]
factor = slide.level_downsamples[LEVEL]

# build tissue & tumor masks
img_RGB = np.array(
    slide.read_region((0, 0), LEVEL, slide.level_dimensions[LEVEL])
)[:, :, :3]

mask_tissue = np.transpose(MaskTissue(img_RGB, RGB_min=50))
mask_tumor = np.transpose(Masktumor(factor, json_path, Y, w_full, h_full))

w, h = mask_tumor.shape[0] // 4, mask_tumor.shape[1] // 4

block_tissue = mask_tissue.reshape(
    mask_tissue.shape[0] // 4, 4, mask_tissue.shape[1] // 4, 4
).sum(axis=(1, 3))
mask_tissue_ds = (block_tissue > 0.75 * 16).astype(int)

mask_tumor_ds = A

# instance-level prediction
Sigma_inv = np.linalg.solve(est['Sigma'], np.eye(est['Sigma'].shape[0]))
beta = Sigma_inv @ (est['mu1'] - est['mu0'])
intercept = (
    0.5 * (est['mu0'] @ Sigma_inv @ est['mu0']
           - est['mu1'] @ Sigma_inv @ est['mu1'])
    + np.log(est['pi'] / (1 - est['pi']))
)

logit = X @ beta + intercept
logit = np.clip(logit, None, 100)
prob = np.exp(logit) / (1 + np.exp(logit))

prob_map = prob.reshape(w, h).copy()
prob_map[prob_map > 1 - np.finfo(np.float64).eps] = 1 - np.finfo(np.float64).eps
prob_map[mask_tissue_ds == 0] = 0

# ── illustration 
a, b = np.where(prob_map == prob_map.max())
mid = a.shape[0] // 2 + 1
patch_tumor = np.array(
    slide.read_region((int(a[mid] * factor * 4), int(b[mid] * factor * 4)), 0, (512, 512))
)[:, :, :3]

plt.figure()
plt.imshow(patch_tumor)
plt.axis('off')
plt.savefig(os.path.join(OUT_DIR, 'pred_tumor.pdf'), bbox_inches='tight')
plt.close()

q01 = np.quantile(prob_map[mask_tissue_ds == 1], 0.01)
a, b = np.where((prob_map < q01) & (prob_map > 0))
mid = a.shape[0] // 2
patch_normal = np.array(
    slide.read_region((int(a[mid] * factor * 4), int(b[mid] * factor * 4)), 0, (512, 512))
)[:, :, :3]

plt.figure()
plt.imshow(patch_normal)
plt.axis('off')
plt.savefig(os.path.join(OUT_DIR, 'pred_normal.pdf'), bbox_inches='tight')
plt.close()

# 3) ground-truth tumor mask
plt.figure()
plt.imshow(mask_tumor_ds, cmap='gray')
plt.axis('off')
plt.savefig(os.path.join(OUT_DIR, 'pred_truth.pdf'), bbox_inches='tight')
plt.close()

# 4) prediction heatmap
plt.figure()
plt.imshow(prob_map, cmap='gray')
plt.axis('off')
plt.savefig(os.path.join(OUT_DIR, 'pred_heatmap.pdf'), bbox_inches='tight')
plt.close()