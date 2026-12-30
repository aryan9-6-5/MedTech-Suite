# MedTech-Suite

Five days, five medical-AI projects, one question: **does a good score survive an honest test?**

Often it does not. Same model and data, only the test changed:

| Project | Easy test | Honest test |
|---|---|---|
| Seizure detection (AUROC, first model) | 0.997 on random windows | **0.754** on patients it never saw |
| Skin lesions (macro AUROC) | 0.979 on a random split | **0.928** with each lesion on one side only |
| Polyp outlines (Dice, ConvNeXt) | 0.909 on the training hospital's images | **0.859** and **0.681** on two other sources |
| Bowel tissue (macro F1) | 0.997 on the same slides | **0.967** on 50 new patients |

Three of the projects set pass marks before training. Two were met: a stronger encoder for polyps, and a seizure model that uses each patient's own baseline (25 of 35 seizures caught, 0.53 false alarms an hour, 5 patients). Two were missed and are reported that way: stain augmentation, and an earlier attempt at the seizure model.

## Try it
**https://medtech-ecg.vercel.app**: look at a real ECG, guess what is wrong, then see what the model and the doctors said. Hide parts of the ECG and watch the model change its mind. It runs in your browser and is a research demo, not medical advice.

The score of the exact model in the demo (macro AUROC 0.921 on all 2,158 test ECGs) can be checked by anyone: run [Check the ECG model](.github/workflows/ecg-model.yml) from the Actions tab. It downloads the public data and fails if the score does not match. A second training run gave the same 0.921.

## Projects

One directory per day.

| Day | Project | Status |
|-----|---------|--------|
| 1 | [PTB-XL arrhythmia classifier](day-1-ptbxl-arrhythmia-classifier) | done, test macro AUROC 0.921 |
| 2 | [HAM10000 skin lesion classifier](day-2-ham10000-skin-lesion-classifier) | done, test macro AUROC 0.928 (split by lesion) |
| 3 | [CHB-MIT seizure detection](day-3-chbmit-seizure-detection) | done, honest patient-level evaluation |
| 4 | [Colorectal histopathology, external validation](day-4-crc-histopathology) | done, external macro-F1 0.967 |
| 5 | [Polyp segmentation, cross-dataset testing](day-5-polyp-segmentation) | done, external Dice 0.770 (ConvNeXt-Tiny) vs 0.690 (ResNet-34) |
