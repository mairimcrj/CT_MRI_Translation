# CT-MRI Translation using CycleGAN

```text
|-Dissertation_CT_MRI_Translation/
    │- Code/
        |- Notebooks/
        |- src/
              |- _init_.py
              |- dataloader.py
              | - datasets.py
              |- main.py
              |- model.py
              |- train.py
              |- utils.py
              |- (evaluation and test scripts described later)
        Dockerfile
        Requirements.txt
    |- Datasets/
        |- Metadata/
                    |-CPTAC-PDA-metadata.csv
                    |-LIHC_metadata.xls
        |- Private_keys/
                    private_mapping_key.csv
                    private_mapping_key_pancreas.csv       
        |- TCGA-LIHC
        |- CPTAC-PDA-preprocessed
    |- Preprocessed_Data/
        |-TCGA-LIHC-preprocessed-1
        |-CPTAC-PDA-preprocessed-1
    |- Results
        |- Experiment_1/
               checkpoint_metrics.csv
              test_metrics.csv
              checkpoint.pt
              images.png
        |- Experiment_2
         ...
        |- Experiment_3
        ...
    |-Video
        video
    |- UoB-Data-Management-Plan-MMcRobbieJimenez
    |- Dissertation_Report.pdf
    README.md
```

Datasets
The 3D DICOMs once downloaded are sorted into train, val and test but these could be downloaded directly from The Cancer Imaging Archive

TCGA-LIHC https://www.cancerimagingarchive.net/collection/tcga-lihc/

CPTAC-PDA https://www.cancerimagingarchive.net/collection/cptac-pda/

For the liver dataset

```text
|- TCGA-LIHC/
        |-train/
                |-CT/
                    |- patient folders with DICOMs
                |- MRI/
                    |- patient folders with DICOMs

         |- val/
                |-CT/
                    |- patient folders with DICOMs
                |- MRI/
                    |- patient folders with DICOMs


          |- test/
                |-CT/
                    |- patient folders with DICOMs
                |- MRI/
                    |- patient folders with DICOMs
```

The same structure is used for the pancreas dataset

```text
|- CPTAC-PDA-preprocessed/
        |-train/
                |-CT/
                    |- patient folders with DICOMs
                |- MRI/
                    |- patient folders with DICOMs

         |- val/
                |-CT/
                    |- patient folders with DICOMs
                |- MRI/
                    |- patient folders with DICOMs


          |- test/
                |-CT/
                    |- patient folders with DICOMs
                |- MRI/
                    |- patient folders with DICOMs
```

Patient meta from The Cancer Imaging Archive is included along with private mapping keys that further anonymised patient IDs to patient_001, patient_002 etc.


Data Ingestion and Curation

```text
|- notebooks/
          |- Sort_into_folders_LIHC.ipynb (Liver data)
          |- Pancreas_sort_and_download.ipynb (Pancreas data)
```

Open the notebook in Google Colab and run the cells in order.

## Data Preprocessing

```text
|- notebooks/
          |- Preprocess_LIHC_resample_first.ipynb
          |- Preprocess_Pancreas_resample_first.ipynb
```

Open the notebook in Google Colab and run the cells in order.

```text
Hyperparameter Tuning
|- notebooks/
          Liver_Hyperparameter_Tuning.ipynb
```

requires imported functions used in Model Training (see below modular code in folder -src/

from src.utils import weights_init from src.datasets import UnpairedDataset from src.model import Generator

from src.dataloader import make_loader (note that line 4 in src.dataloader needs to have a . in front of datasets "from .datasets import UnpairedDataset" instead of "from datasets import UnpairedDataset" as used in the main code in the GPU)

Open the notebook in Google Colab and run the cells in order (GPU recommended).

Model Training, Validation and Testing (Modular Python training Code)
Done using University GPU Hex container running Docker via Hare

```text
|- src/
              |- _init_.py
              |- dataloader.py
              | - datasets.py
              |- main.py
              |- model.py
              |- train.py
              |- utils.py
              |- (evaluation and test scripts described later)
        Dockerfile
        Requirements.txt
```

Instructions to run:

First create the container (Build the Docker Image)

hare build -t mmcmj20/myproject . (change for your user name and project name such as hare build -t username/projectname . )

Second run the script

hare run --rm --gpus device=2
              -v /mnt/fast0/mmcmj20/project/data/:/app/data
              -v ~project/outputs:/app/outputs
              -v ~project/src:/app/src
              -w /app/src/mmcmj20/myproject/python main.py
my username is mmcmj20

select the device number on the GPU you want device=2

my datasets were in scratch storage /mnt/fast0/mmcmj20

my container was called myproject

the script to use is main.py but change this to the script you want to run

```text
Model Training .py files all inside |-src/
Training Liver
|- main.py (set identity_loss = False for baseline and identity_loss = True for training with identity_loss)
|- main_optimise_1.py
Validation Liver
|- evaluation.py
|- evaluation_optimise_1.py
|- evaluation_identity_loss.py
Test Liver
|- test_evaluation.py
|- test_evaluation_optimise_1.py
|- test_evaluation_identity_loss.py
Training Pancreas
|- pancreas_main.py
|- pancreas_identity_loss.py
Validation Pancreas
|- pancreas_evaluation.py
|- pancreas_evaluation_identity_loss.py
Test Pancreas
|- pancreas_test_evaluation.py
|- pancreas_test_evaluation_identity_loss.py
Cross-organ
|- test_evaluation_identity_loss_on_pancreas.py
|- pancreas_test_evaluation_identity_loss_on_liver.py
```

When training the checkpoints and image at each epoch are stored in a datastamped checkpoint folder inside "training_runs" but these paths can be changed as required.

Results
The best model checkpoint, images and CSV metric files were retrieved from scratch storage and stored for each experiment as follows:

```text
|- Results
        |- Experiment_1/
               checkpoint_metrics.csv
              test_metrics.csv
              checkpoint.pt
              images.png
        |- Experiment_2
         ...
        |- Experiment_3
```


Colab paid products-Cancel Google AI contracts here
