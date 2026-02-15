# Runs the testing script for HINA

source .env

uv run python -m src.scripts.test.hina_test \
    --cedar-path "$DATASET_PATH_CEDAR" \
    --ckpt-path "$TEST_CKPT_PATH" \
    --batch-size $TEST_BATCH_SIZE \
    --num-workers $TEST_NUM_WORKERS 
