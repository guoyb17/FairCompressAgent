"""Diagnose the archived CUDA baseline's arithmetic policy on the affected batch."""
import csv
import torch
from faircompressagent.experiments.protocol import ExperimentConfig
from faircompressagent.experiments.store import RunStore
from faircompressagent.experiments.engine import Engine, base_model

c = ExperimentConfig.read("configs/experiment.json")
s = RunStore(c)
e = Engine(c, s)
index = next(i for i, x in enumerate(e.validation) if x.sample_id == "b87189437f6c0711b50b7eaed0a4774a")
first = index // 64 * 64
inputs, _ = next(iter(e.loader(e.validation[first:first + 64])))
records = []
with s.model_job("preflight/arithmetic-diagnosis"):
    model = base_model(c.checkpoint).cuda()
    for tf32 in (True, False):
        for deterministic in (False, True):
            torch.backends.cudnn.allow_tf32 = tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.deterministic = deterministic
            with torch.inference_mode():
                logits = model(inputs.cuda())[index-first].cpu()
            row = {"cudnn_tf32": tf32, "cudnn_deterministic": deterministic,
                   "prediction": int(logits.argmax()), "logit_1": float(logits[1]), "logit_5": float(logits[5])}
            records.append(row)
            print(row, flush=True)
s.save("preflight/arithmetic-diagnosis.json", records)
