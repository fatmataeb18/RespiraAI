# RespiraAI
An AI-powered system for respiratory sound analysis and classification using Digital Signal Processing (DSP) and Deep Learning.  The system analyzes lung sound recordings and classifies respiratory patterns into Normal, Crackles, Wheezes, and Both.

## Dataset

This project uses the **HF_Lung_V1** respiratory sound dataset.

**Dataset Source:** [HF_Lung_V1 – GitLab](https://gitlab.com/techsupportHF/HF_Lung_V1)

The dataset contains lung sound recordings and their corresponding annotations, provided by Heroic-Faith Medical Science Co. Ltd.

### Dataset Information
- Audio recordings of lung sounds.
- 15-second audio segments.
- Corresponding annotation files in `.txt` format.
- Original dataset organization includes `train` and `test` folders.

### Data Preparation
The original dataset was processed to meet the requirements of our training pipeline. Audio files were paired with their corresponding label files, and the dataset was organized for model training and validation.

### License and Attribution

HF_Lung_V1 is licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

Original dataset: https://gitlab.com/techsupportHF/HF_Lung_V1

Related research paper: https://doi.org/10.1371/journal.pone.0254134

We acknowledge the original dataset creators and providers for making this respiratory sound database available for research.
