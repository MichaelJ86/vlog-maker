"""Dev tool: text embeddings for tools/scene_prompts.py -> models/scene_labels.npz.
Needs: pip install onnxruntime tokenizers, and Xenova/clip-vit-base-patch32 text_model_quantized.onnx
+ tokenizer.json in the folder given as argv[1]."""
import os
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_prompts import SCENES  # noqa: E402

src = sys.argv[1]
tok = Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
sess = ort.InferenceSession(os.path.join(src, "text_model_quantized.onnx"))
keys, embs = [], []
for k, prompts in SCENES.items():
    for p in prompts:
        ids = tok.encode(p).ids
        e = sess.run(None, {"input_ids": np.array([ids], np.int64)})[0][0]
        embs.append(e / np.linalg.norm(e))
        keys.append(k)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "scene_labels.npz")
np.savez_compressed(out, keys=np.array(keys), emb=np.array(embs, np.float16))
print(out, len(keys))
