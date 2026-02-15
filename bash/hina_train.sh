# Runs the training script for HINA

source .env

uv run python -m src.scripts.train.hina_train \
    --cedar-path "$DATASET_PATH_CEDAR" \
    --batch-size $TRAIN_BATCH_SIZE \
    --num-workers $TRAIN_NUM_WORKERS \
    --epochs $TRAIN_EPOCHS 
