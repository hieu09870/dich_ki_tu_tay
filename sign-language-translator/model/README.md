# Model Directory

This directory stores the converted TensorFlow.js model files (`model.json` and `group1-shard1of1.bin`) along with `label_map.json` and `scaler_params.json`.

To generate these files, follow the training steps in `../training/`:
```bash
cd ../training
pip install -r requirements.txt
python collect_data.py
python train_model.py
python convert_to_tfjs.py --output-dir ../model
```

The web application runs using the built-in rule-based geometric classifier by default, so having trained model files here is optional for enhanced accuracy!
