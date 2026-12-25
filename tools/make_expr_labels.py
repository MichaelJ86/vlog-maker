"""Dev tool: CLIP text embeddings for 'is someone visibly laughing?' -> models/expr_labels.npz.
Same model files as make_scene_labels.py (folder given as argv[1])."""
import os
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

PROMPTS = {
    "smile": ["a child laughing out loud", "a person with a big smile laughing", "a happy laughing face",
              "a toddler giggling with a wide open smile", "a kid grinning happily"],
    "plain": ["a child concentrating seriously", "a person with a neutral face", "a child studying at a desk",
              "a child looking down at a book", "a calm expressionless face", "a child talking with a serious face",
              "a room with no people", "a blurry photo of the floor"],
}
src = sys.argv[1]
tok = Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
sess = ort.InferenceSession(os.path.join(src, "text_model_quantized.onnx"))
keys, embs = [], []
for k, ps in PROMPTS.items():
    for p in ps:
        e = sess.run(None, {"input_ids": np.array([tok.encode(p).ids], np.int64)})[0][0]
        embs.append(e / np.linalg.norm(e))
        keys.append(k)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "expr_labels.npz")
np.savez_compressed(out, keys=np.array(keys), emb=np.array(embs, np.float16))
print(out, len(keys))
