"""Causal replay of the independently fitted AE cadence challenger."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from ae_train import Head, TASKS
from features import phase_signal
from stream_active import snapshot
from token_views import read_tokens


class DetectorAE:
    def __init__(self, weights, selection, task):
        self.config = json.loads(selection.read_text())
        if sha256(weights.read_bytes()).hexdigest() != self.config['weight_sha256']:
            raise ValueError('AE weights differ from selection')
        pack = torch.load(weights, map_location='cpu', weights_only=True)
        if pack['schema'] != 'adaptive-v4-ae-v1':
            raise ValueError('Unexpected AE checkpoint')
        self.view = pack['view']
        self.task = np.eye(len(TASKS), dtype=np.float32)[TASKS.index(task)]
        self.members = []
        self.states = []
        for row in pack['members']:
            model = Head(row['dimension'], pack['kind'])
            model.load_state_dict(row['state'])
            self.members.append((model.eval(), row['center'].numpy(), row['scale'].numpy()))
            self.states.append(None)

    def features(self, packet):
        if self.view == 'pooled':
            return snapshot(packet, {'ae'})['ae'].astype(np.float32)
        if self.view == 'layers':
            keys = ('a5','a11','a17','a18')
            values = snapshot(packet, set(keys))
            return np.concatenate([values[k].ravel() for k in keys])
        tokens = read_tokens(packet)
        arr = tokens['tok_final'].reshape(4,4,64)
        return np.concatenate((arr[-1].ravel(), (arr[-1]-arr[0]).ravel(), tokens['tok_stats']))

    @torch.inference_mode()
    def score(self, path, step):
        with np.load(path, allow_pickle=False) as packet:
            features = self.features(packet)
        logits = []
        for i, (model, center, scale) in enumerate(self.members):
            raw = np.clip((features-center)/scale,-7,7)
            x = np.concatenate((raw,self.task,phase_signal(step)))
            out, self.states[i] = model(torch.from_numpy(x)[None,None], self.states[i])
            logits.append(out[0,0].numpy())
        return np.mean(logits, axis=0)

    def prefix(self, logits, onset_score, hard_alarm):
        if hard_alarm:
            return 50
        q = 1. / (1. + np.exp(-np.clip(logits,-60,60)))
        forms = {'max':q.max(), 'short':np.dot(q,(.60,.30,.10)), 'mid':np.dot(q,(.15,.55,.30))}
        weight = self.config['weight']
        gate = (1-weight)*onset_score + weight*forms[self.config['form']]
        low, high = self.config['thresholds']
        return 10 if gate > high else 25 if gate > low else 50
