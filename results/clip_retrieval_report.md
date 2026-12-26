# Multimodal ResNet50-CLIP Retrieval Report

- Indexed unlabeled images (`data/seg_pred/seg_pred/`): **7301**
- Image encoding speed: **444.2 img/s** (16.44s total)
- Batched query time (6 text queries vs 7301 images): **225.69 ms**

## Zero-Shot Predicted Class Distribution (`seg_pred/`)

| Class | Predicted Count |
|---|---:|
| buildings | 1007 |
| forest | 1180 |
| glacier | 1351 |
| mountain | 1190 |
| sea | 1213 |
| street | 1360 |

## Top-5 Text-to-Image Retrieval Results

### Query: "snowy rocky mountain peak under clouds"
- #1 (`sim=0.7345`): `data/seg_pred/seg_pred/12941.jpg`
- #2 (`sim=0.7281`): `data/seg_pred/seg_pred/18067.jpg`
- #3 (`sim=0.7266`): `data/seg_pred/seg_pred/806.jpg`
- #4 (`sim=0.7257`): `data/seg_pred/seg_pred/9150.jpg`
- #5 (`sim=0.7248`): `data/seg_pred/seg_pred/10538.jpg`

### Query: "tall urban buildings and glass architecture"
- #1 (`sim=0.7583`): `data/seg_pred/seg_pred/22170.jpg`
- #2 (`sim=0.7539`): `data/seg_pred/seg_pred/21384.jpg`
- #3 (`sim=0.7535`): `data/seg_pred/seg_pred/7540.jpg`
- #4 (`sim=0.7527`): `data/seg_pred/seg_pred/11531.jpg`
- #5 (`sim=0.7513`): `data/seg_pred/seg_pred/7296.jpg`

### Query: "dense green woodland trees and foliage"
- #1 (`sim=0.7945`): `data/seg_pred/seg_pred/9380.jpg`
- #2 (`sim=0.7917`): `data/seg_pred/seg_pred/23345.jpg`
- #3 (`sim=0.7908`): `data/seg_pred/seg_pred/11996.jpg`
- #4 (`sim=0.7895`): `data/seg_pred/seg_pred/19442.jpg`
- #5 (`sim=0.7891`): `data/seg_pred/seg_pred/1802.jpg`

### Query: "massive frozen blue glacial ice"
- #1 (`sim=0.7537`): `data/seg_pred/seg_pred/17068.jpg`
- #2 (`sim=0.7509`): `data/seg_pred/seg_pred/3668.jpg`
- #3 (`sim=0.7500`): `data/seg_pred/seg_pred/5480.jpg`
- #4 (`sim=0.7490`): `data/seg_pred/seg_pred/7526.jpg`
- #5 (`sim=0.7486`): `data/seg_pred/seg_pred/15006.jpg`

### Query: "open blue ocean waves and horizon"
- #1 (`sim=0.7446`): `data/seg_pred/seg_pred/9552.jpg`
- #2 (`sim=0.7438`): `data/seg_pred/seg_pred/23311.jpg`
- #3 (`sim=0.7436`): `data/seg_pred/seg_pred/11576.jpg`
- #4 (`sim=0.7406`): `data/seg_pred/seg_pred/21425.jpg`
- #5 (`sim=0.7386`): `data/seg_pred/seg_pred/6094.jpg`

### Query: "busy city road with cars and sidewalks"
- #1 (`sim=0.7772`): `data/seg_pred/seg_pred/15262.jpg`
- #2 (`sim=0.7772`): `data/seg_pred/seg_pred/13261.jpg`
- #3 (`sim=0.7767`): `data/seg_pred/seg_pred/16836.jpg`
- #4 (`sim=0.7765`): `data/seg_pred/seg_pred/4138.jpg`
- #5 (`sim=0.7751`): `data/seg_pred/seg_pred/11520.jpg`
