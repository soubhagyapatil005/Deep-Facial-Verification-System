# Deep Facial Verification System
Siamese CNN (pretrained ResNet-50), contrastive loss, Adam, batch 32, 50 epochs.

## Run (Python 3.10-3.12)
    pip install -r requirements.txt
    python prepare_data.py      # downloads LFW and builds the pairs
    python train.py             # use a GPU (e.g. Google Colab)
    python evaluate.py          # metrics and confusion matrix
    streamlit run app.py        # Verified / Not Verified demo

Results are saved in `outputs/`. Copy the measured values into the report.
Quick trial run: `python train.py --epochs 2`.

## Notes
- Dataset: Labeled Faces in the Wild. Test people are not used in training.
- Early ResNet layers are frozen; the last block uses a lower learning rate (1e-5).
- The threshold is chosen on validation data, never on test data.
- No liveness / anti-spoofing: a printed photo can fool it. Do not use for real security.
