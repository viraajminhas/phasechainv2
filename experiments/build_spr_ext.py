"""Part 7 data build: the later SPRSound test sets (BioCAS 2023, 2024, 2025), never used by this project, put through
the IDENTICAL preprocessing, rule-based cycle detector and frozen AST encoder as the BioCAS-2022 data.

Nothing existing is overwritten: audio goes to {audio cache}/sprsound_ext/, labels and features to
C:/Projects/PhaseChainV3/ext/. The combined dataset 'sprsound_ext' = the 2022 TRAIN rows copied verbatim (same order,
same features, so FIT/VAL and every trained model are unchanged) + the external rows as split 'test' with 'ext_set'.

Record labels: 2023 has them (Poor Quality -> diagnosis IGN, as in 2022); 2024 and 2025 have event annotations only, so
their diagnosis is IGN (findings only). Event parsing, finding ids and diagnosis ids use the 2022 loader's own functions.

usage (desktop):  python build_spr_ext.py labels   (preprocess + detector, parallel CPU)
                  python build_spr_ext.py feats    (AST features, GPU) then assembles the combined files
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
EXT = os.path.join(V3, 'ext')
SETS = [('2023', 'BioCAS2023/test2023_json', 'BioCAS2023/test2023_wav'),
        ('2024', 'BioCAS2024/test2024_json', 'BioCAS2024/test2024_wav'),
        ('2025', 'BioCAS2025/test2025_json', 'BioCAS2025/test2025_wav')]
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'

os.chdir(REPO)
sys.path.insert(0, REPO)


def ext_records():
    from data import sprsound as S
    recs, skipped = [], []
    for year, jd, wd in SETS:
        jdir, wdir = os.path.join(SPR, jd), os.path.join(SPR, wd)
        for fname in sorted(os.listdir(jdir)):
            if not fname.endswith('.json'):
                continue
            rid = fname[:-5]
            wav = os.path.join(wdir, rid + '.wav')
            if not os.path.isfile(wav):
                skipped.append((rid, 'missing wav')); continue
            try:
                pid = int(rid.split('_')[0])
                j = S._parse_json(os.path.join(jdir, fname))
            except Exception as ex:   # noqa: BLE001
                skipped.append((rid, str(ex))); continue
            ra = j.get('record_annotation')
            diag, qual = S._record_to_diag_quality(ra) if ra is not None else (S.IGNORE_INDEX, 1)
            cyc, fnd = S._events_to_cycles(j.get('event_annotation', []))
            if not cyc:
                if qual == 0:
                    cyc, fnd = [(0.0, S.PQ_SYNTH_EVENT_SEC)], [S.IGNORE_INDEX]
                else:
                    skipped.append((rid, 'no usable events')); continue
            r = S.SPRSoundRecord(recording_id=rid, patient_id=pid, wav_path=wav, json_path=os.path.join(jdir, fname),
                                 split='test', record_annotation=S._norm(ra) if ra is not None else '',
                                 diagnosis_id=diag, quality=qual, cycles=cyc, cycle_findings=fnd)
            r.ext_set = year
            recs.append(r)
    print('external records %d, skipped %d %s' % (len(recs), len(skipped), skipped[:5]), flush=True)
    return recs


def build_labels():
    from concurrent.futures import ProcessPoolExecutor
    from omegaconf import OmegaConf
    from data.build_step_labels import _process_one_record
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    cfg = OmegaConf.merge(OmegaConf.load('configs/base.yaml'), OmegaConf.load('configs/spr.yaml'))
    assert cfg.dataset.name == 'sprsound'
    recs = ext_records()
    years = {r.recording_id: r.ext_set for r in recs}
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'sprsound_ext'); os.makedirs(adir, exist_ok=True)
    os.makedirs(EXT, exist_ok=True)
    args = [(r, cfg.dataset.modality, cfg.audio.sample_rate, cfg.audio.window_sec, cfg.quality_gate.min_snr_db,
             cfg.quality_gate.min_cycles_detected, cfg.dataset.name) for r in recs]
    t0, n, bad = time.time(), 0, []
    out = os.path.join(EXT, 'sprsound_ext_rows.jsonl')
    with open(out + '.tmp', 'w') as f, ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as ex:
        for rid, label, payload in ex.map(_process_one_record, args, chunksize=4):
            if label is None:
                bad.append((rid, payload)); continue
            np.save(os.path.join(adir, rid + '.npy'), payload)
            label['ext_set'] = years[rid]
            f.write(json.dumps(label) + '\n'); n += 1
            if n % 250 == 0:
                print('%d/%d %.0fs' % (n, len(args), time.time() - t0), flush=True)
    os.replace(out + '.tmp', out)
    print('labels: %d rows, %d failed %s -> %s' % (n, len(bad), bad[:3], out), flush=True)


def build_feats():
    import torch
    from models.encoder import ASTEncoder
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    rows = [json.loads(l) for l in open(os.path.join(EXT, 'sprsound_ext_rows.jsonl'))]
    ids = [r['recording_id'] for r in rows]
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'sprsound_ext')
    enc = ASTEncoder(HF_ID, cache_dir=os.path.join(REPO, 'checkpoints', 'encoder_cache'), freeze=True).to('cuda').eval()
    base_F = np.load(os.path.join(V3, 'feats', 'sprsound_audioset.npy'), mmap_mode='r')
    T = base_F.shape[1]
    a0 = np.load(os.path.join(adir, ids[0] + '.npy'))
    n_win = max(1, (len(a0) + enc.window_samples - 1) // enc.window_samples)
    assert n_win * enc.n_time_patches == T, 'external audio length gives %d frames, 2022 cache has %d' % (n_win * enc.n_time_patches, T)
    feats = np.zeros((len(ids), T, enc.d_model), dtype=np.float16)
    t0 = time.time()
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
            if (i // 24) % 40 == 0:
                print('feats %d/%d %.0fs' % (i + len(audio), len(ids), time.time() - t0), flush=True)
    # combined dataset: 2022 TRAIN rows verbatim (same order) + external rows
    base_rows = [json.loads(l) for l in open(os.path.join(REPO, 'step_labels', 'sprsound_labels.jsonl'))]
    base_ids = json.load(open(os.path.join(V3, 'feats', 'sprsound_ids.json')))
    assert base_ids == [r['recording_id'] for r in base_rows]
    keep = [i for i, r in enumerate(base_rows) if r['split'] != 'test']
    os.makedirs(os.path.join(EXT, 'step_labels'), exist_ok=True)
    with open(os.path.join(EXT, 'step_labels', 'sprsound_ext_labels.jsonl'), 'w') as f:
        for i in keep:
            f.write(json.dumps(base_rows[i]) + '\n')
        for r in rows:
            f.write(json.dumps(r) + '\n')
    all_ids = [base_ids[i] for i in keep] + ids
    json.dump(all_ids, open(os.path.join(V3, 'feats', 'sprsound_ext_ids.json'), 'w'))
    F = np.concatenate([np.asarray(base_F[keep]), feats])
    np.save(os.path.join(V3, 'feats', 'sprsound_ext_audioset.npy'), F)
    print('combined: %d train rows + %d external rows, features %s, finite %s' % (
        len(keep), len(rows), F.shape, bool(np.isfinite(F[-len(rows):].astype(np.float32)).all())), flush=True)
    print('BUILD_EXT_DONE', flush=True)


if __name__ == '__main__':
    {'labels': build_labels, 'feats': build_feats}[sys.argv[1]]()
