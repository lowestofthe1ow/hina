<div align="center">

<h1>HINA: Hybrid Writer-Independent-Dependent Network for Signature Authentication</h1>

</div>

We utilize a hybrid approach to signature verification in an attempt to make the best of the advantages of writer-dependent and writer-independent approaches. Our system utilizes a base model trained for general inference. When users are first enrolled into the system, any queries will use this base model until the system has collected enough signatures, after which it begins to train a fine-tuned copy of the model using the collected data. This fine-tuned model will then be used for further inference and will be re-trained whenever the user uploads signatures.

## Sample project directory structure

```
hina
├── bash
├── checkpoints
├── data
│   └── cedar
│       ├── full_forg
│       └── full_org
├── src
│   ├── datasets
│   │   └── cedar
│   ├── engines
│   ├── scripts
│   │   ├── test
│   │   └── train
│   └── utils
│       └── transforms
└── tb_logs
```

## `.env` configuration

Create a `.env` file at the root directory containing the following information.

```env
# Dataset files
DATASET_PATH_CEDAR=data/cedar

# Training configs
TRAIN_BATCH_SIZE=128
TRAIN_NUM_WORKERS=15
TRAIN_EPOCHS=20

# Testing configs
TEST_CKPT_PATH=""
TEST_BATCH_SIZE=16
TEST_NUM_WORKERS=15
```
