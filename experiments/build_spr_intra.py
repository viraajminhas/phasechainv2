"""Part 10 data build: the SPRSound BioCAS-2022 INTRA-patient test set (379 recordings, 162 patients, all of whom
also appear in train2022), never read by Parts 1-9. Same preprocessing, rule-based detector and frozen AST encoder
as the 2022 data (the Part-7 build_spr_ext.py code path, with a different source folder).

Nothing existing is overwritten: audio goes to {audio cache}/sprsound_intra/, labels and features to
C:/Projects/PhaseChainV3/intra/ and feats/sprsound_intra_*. The combined dataset 'sprsound_intra' = the 2022 TRAIN
rows copied verbatim (same order, same features, so FIT/VAL and every model trained on them are unchanged) + the
intra-patient rows as split 'test'.

Hard checks: every json has a wav; no failed rows; no id clash with any id used by Parts 1-9 (train2022, inter-patient
test, 2023-2025 tests); every intra patient id is a train2022 patient (the documented property of this split);
FIT/VAL rows identical to the 'sprsound' dataset.

A recording whose preprocessing fails stops the build (hard stop; pre-registered): the intra set is then not
used for any outcome until the failure is logged and the Part-10 text amended.

usage (desktop, ONLY after the Part-10 freeze; both modes call the Part-10 freeze gate):
    python build_spr_intra.py labels   (preprocess + detector, parallel CPU)
    python build_spr_intra.py feats    (AST features, GPU) then assembles the combined files
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np

REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'
SPR = r'C:\Users\viraa\datasets\SPRSound'
V3 = r'C:\Projects\PhaseChainV3'
OUT = os.path.join(V3, 'intra')
JDIR, WDIR = 'BioCAS2022/test2022_json/intra_test_json', 'BioCAS2022/test2022_wav'
USED = ['BioCAS2022/train2022_json', 'BioCAS2022/test2022_json/inter_test_json', 'BioCAS2023/test2023_json',
        'BioCAS2024/test2024_json', 'BioCAS2025/test2025_json']
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'

os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(1, V3)


def gate():
    import part10_gate
    part10_gate.freeze_gate(os.path.join(V3, 'alloc', 'part10_constants.json'), base=V3)


def ids_in(d):
    return {f[:-5] for f in os.listdir(os.path.join(SPR, d)) if f.endswith('.json')}


def intra_records():
    from data import sprsound as S
    used = set().union(*[ids_in(d) for d in USED])
    train_pat = {int(x.split('_')[0]) for x in ids_in(USED[0])}
    recs, skipped = [], []
    jdir, wdir = os.path.join(SPR, JDIR), os.path.join(SPR, WDIR)
    for fname in sorted(os.listdir(jdir)):
        if not fname.endswith('.json'):
            continue
        rid = fname[:-5]
        assert rid not in used, 'id clash with data used by Parts 1-9: ' + rid
        wav = os.path.join(wdir, rid + '.wav')
        assert os.path.isfile(wav), 'missing wav ' + rid
        pid = int(rid.split('_')[0])
        assert pid in train_pat, 'intra patient not in train2022: %d' % pid
        j = S._parse_json(os.path.join(jdir, fname))
        ra = j.get('record_annotation')
        diag, qual = S._record_to_diag_quality(ra)
        cyc, fnd = S._events_to_cycles(j.get('event_annotation', []))
        if not cyc:
            if qual == 0:
                cyc, fnd = [(0.0, S.PQ_SYNTH_EVENT_SEC)], [S.IGNORE_INDEX]
            else:
                skipped.append((rid, 'no usable events')); continue
        r = S.SPRSoundRecord(recording_id=rid, patient_id=pid, wav_path=wav, json_path=os.path.join(jdir, fname),
                             split='test', record_annotation=S._norm(ra), diagnosis_id=diag, quality=qual,
                             cycles=cyc, cycle_findings=fnd)
        recs.append(r)
    print('intra records %d, skipped %d %s' % (len(recs), len(skipped), skipped[:5]), flush=True)
    return recs, skipped


def build_labels():
    gate()
    from concurrent.futures import ProcessPoolExecutor
    from omegaconf import OmegaConf
    from data.build_step_labels import _process_one_record
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    cfg = OmegaConf.merge(OmegaConf.load('configs/base.yaml'), OmegaConf.load('configs/spr.yaml'))
    assert cfg.dataset.name == 'sprsound'
    recs, skipped = intra_records()
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'sprsound_intra'); os.makedirs(adir, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    args = [(r, cfg.dataset.modality, cfg.audio.sample_rate, cfg.audio.window_sec, cfg.quality_gate.min_snr_db,
             cfg.quality_gate.min_cycles_detected, cfg.dataset.name) for r in recs]
    t0, n, bad = time.time(), 0, []
    out = os.path.join(OUT, 'sprsound_intra_rows.jsonl')
    with open(out + '.tmp', 'w') as f, ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as ex:
        for rid, label, payload in ex.map(_process_one_record, args, chunksize=4):
            if label is None:
                bad.append((rid, payload)); continue
            np.save(os.path.join(adir, rid + '.npy'), payload)
            f.write(json.dumps(label) + '\n'); n += 1
    assert not bad, 'failed rows: %s' % bad[:5]
    os.replace(out + '.tmp', out)
    print('labels: %d rows, %d skipped (no usable events), 0 failed -> %s [%.0fs]' % (n, len(skipped), out, time.time() - t0), flush=True)


def build_feats():
    gate()
    import torch
    from models.encoder import ASTEncoder
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    rows = [json.loads(l) for l in open(os.path.join(OUT, 'sprsound_intra_rows.jsonl'))]
    ids = [r['recording_id'] for r in rows]
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'sprsound_intra')
    enc = ASTEncoder(HF_ID, cache_dir=os.path.join(REPO, 'checkpoints', 'encoder_cache'), freeze=True).to('cuda').eval()
    base_F = np.load(os.path.join(V3, 'feats', 'sprsound_audioset.npy'), mmap_mode='r')
    T = base_F.shape[1]
    a0 = np.load(os.path.join(adir, ids[0] + '.npy'))
    n_win = max(1, (len(a0) + enc.window_samples - 1) // enc.window_samples)
    assert n_win * enc.n_time_patches == T, 'intra audio length gives %d frames, 2022 cache has %d' % (n_win * enc.n_time_patches, T)
    feats = np.zeros((len(ids), T, enc.d_model), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, len(ids), 24):
            audio = np.stack([np.load(os.path.join(adir, r + '.npy')).astype(np.float32) for r in ids[i:i + 24]])
            assert audio.shape[1] == len(a0), 'variable audio length'
            pad = n_win * enc.window_samples - audio.shape[1]
            if pad > 0:
                audio = np.pad(audio, ((0, 0), (0, pad)))
            iv = enc.feature_extractor(list(audio.reshape(-1, enc.window_samples)), sampling_rate=16000,
                                       return_tensors='pt')['input_values'].to('cuda')
            h = enc.model(input_values=iv).last_hidden_state[:, 2:, :]
            h = h.view(-1, enc.n_freq_patches, enc.n_time_patches, enc.d_model).mean(dim=1).reshape(len(audio), T, enc.d_model)
            feats[i:i + len(audio)] = h.float().cpu().numpy().astype(np.float16)
    base_rows = [json.loads(l) for l in open(os.path.join(REPO, 'step_labels', 'sprsound_labels.jsonl'))]
    base_ids = json.load(open(os.path.join(V3, 'feats', 'sprsound_ids.json')))
    assert base_ids == [r['recording_id'] for r in base_rows]
    keep = [i for i, r in enumerate(base_rows) if r['split'] != 'test']
    os.makedirs(os.path.join(OUT, 'step_labels'), exist_ok=True)
    with open(os.path.join(OUT, 'step_labels', 'sprsound_intra_labels.jsonl'), 'w') as f:
        for i in keep:
            f.write(json.dumps(base_rows[i]) + '\n')
        for r in rows:
            f.write(json.dumps(r) + '\n')
    all_ids = [base_ids[i] for i in keep] + ids
    assert len(set(all_ids)) == len(all_ids), 'duplicate ids'
    json.dump(all_ids, open(os.path.join(V3, 'feats', 'sprsound_intra_ids.json'), 'w'))
    F = np.concatenate([np.asarray(base_F[keep]), feats])
    np.save(os.path.join(V3, 'feats', 'sprsound_intra_audioset.npy'), F)
    assert np.isfinite(F[-len(rows):].astype(np.float32)).all(), 'non-finite intra features'
    import hashlib
    for f in (os.path.join(OUT, 'step_labels', 'sprsound_intra_labels.jsonl'), os.path.join(V3, 'feats', 'sprsound_intra_ids.json'),
              os.path.join(V3, 'feats', 'sprsound_intra_audioset.npy')):
        print('sha256 %s %s' % (hashlib.sha256(open(f, 'rb').read()).hexdigest(), f), flush=True)
    print('combined: %d train rows + %d intra rows, features %s, all finite' % (len(keep), len(rows), F.shape), flush=True)
    print('BUILD_INTRA_DONE', flush=True)


if __name__ == '__main__':
    {'labels': build_labels, 'feats': build_feats}[sys.argv[1]]()
