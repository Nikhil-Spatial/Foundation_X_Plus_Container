"""Re-evaluate saved CANDID-PTX checkpoints with foreground (pooled) Dice.

For each run directory it picks
  * best-student / best-teacher: the segmentation epoch with the highest focused
    validation mean Dice in the run's export_csvFile.csv (the number used in the curves),
  * last: the last finished epoch (last_checkpoint.txt),
loads ckpt_E<epoch>_TH*.pth, and evaluates BOTH the Student ('model') and the
Teacher ('teacher_model') of that checkpoint on the validation and test splits.

Metrics (threshold 0.5 on the sigmoid, same as utils_segmentation.dice_score):
  pooled_dice    foreground Dice over all pixels of the split (the log's "CANDID-PTX Dice")
  mean_dice      per-image Dice averaged over images, empty/empty = 1 (the CSV DICE column)
  pos_mean_dice  per-image Dice averaged over images that contain pneumothorax
  neg_empty_rate fraction of images without pneumothorax predicted completely empty

The validation mean_dice must reproduce the CSV value of the same epoch; the script
fails if it does not (|diff| > 0.05), which guards against building the model wrongly.

Usage (from the repository root):
  ./nvidia.sh python ../evaluation/eval_candid_seg_dice.py --out ../seg_dice_eval \
      ../candid_seg_seed_100 ../candid_cls_seg_seed_100 ...
Optional: --epochs 147,148,200 (evaluate these epochs instead of best/last).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / 'base'
ARK = '/data/jliang12/dongaoma/Ark_models/TSconsist_NoOD_MIMIC_CheXpert_ChestXray14_RSNAPneumonia_VinDrCXR_Shenzhen_ep200.pth.tar'

# Same model-defining options as experiment_scripts/common.sh
TRAIN_CLI = ['--taskcomponent', 'foundation_x5_pretraining', '--numClasses', '1',
             '--dataset_file', 'foundation6Ark6_datasets', '--classification_dataset', 'foundation6Ark6_datasets',
             '-c', 'config/DINO/DINO_4scale_swinBASE.py', '--imgsize', '224', '--backbonemodel', 'Swin-B',
             '--init', 'ark', '--backbone_dir', ARK, '--modelEMA', 'True_Epoch',
             '--options', 'dn_scalar=100', 'embed_init_tgt=TRUE', 'dn_label_coef=1.0',
             'dn_bbox_coef=1.0', 'use_ema=False', 'dn_box_noise_scale=1.0']


def build_model(out_dir):
    import torch
    sys.path.insert(0, str(REPO))
    import main_Consolidated as mc
    from util.slconfig import SLConfig
    parser = argparse.ArgumentParser(parents=[mc.get_args_parser()], add_help=False)
    args = parser.parse_args(TRAIN_CLI + ['--output_dir', str(out_dir)])
    # Same steps as main_Consolidated.main() before build_model_main().
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    for k, v in cfg._cfg_dict.to_dict().items():
        if hasattr(args, k):
            raise ValueError('Key {} can used by args only'.format(k))
        setattr(args, k, v)
    args.use_ema = getattr(args, 'use_ema', False) or False
    args.debug = False
    args.num_classes, args.dn_labelbook_size = 14, 15  # foundation_x5_pretraining
    model, _, _ = mc.build_model_main(args)
    model = model.cuda().eval()
    return model, args, mc.DATASETS_HEADS['CANDIDPTX_SEG']


def loader(split, imgsize):
    import torch
    import datasets_medical as dm
    from config.config_datasets import DATASETS_CONFIG
    split_list = DATASETS_CONFIG['seg_candidptx_valList' if split == 'valid' else 'seg_candidptx_testList']
    ds = dm.Candid_PTX_PXSDataset([(DATASETS_CONFIG['seg_candidptx_root'], split_list)],
                                  image_size=(imgsize, imgsize), mode=split)
    return torch.utils.data.DataLoader(ds, batch_size=24, shuffle=False, num_workers=8, pin_memory=True)


def evaluate(model, head, data):
    import torch
    inter = pred = true = 0
    per_image, positive = [], []
    device = next(model.parameters()).device
    with torch.no_grad():
        for img, mask in data:
            out, _, _ = model.backbone[0].extra_features_seg(img.to(device).float(), head_n=head)
            p = (torch.sigmoid(out) > 0.5).flatten(1)
            t = (mask.to(device).float() > 0.5).flatten(1)
            i, ps, ts = (p & t).sum(1).double(), p.sum(1).double(), t.sum(1).double()
            inter += i.sum().item(); pred += ps.sum().item(); true += ts.sum().item()
            dice = torch.where(ps + ts == 0, torch.ones_like(i), 2 * i / (ps + ts).clamp(min=1))
            per_image += dice.tolist(); positive += (ts > 0).tolist()
    pos = [d for d, f in zip(per_image, positive) if f]
    neg = [d for d, f in zip(per_image, positive) if not f]
    return {'pooled_dice': 100 * (2 * inter / (pred + true) if pred + true else 1.0),
            'mean_dice': 100 * sum(per_image) / len(per_image),
            'pos_mean_dice': 100 * sum(pos) / len(pos) if pos else float('nan'),
            'neg_empty_rate': 100 * sum(neg) / len(neg) if neg else float('nan'),
            'images': len(per_image), 'positive_images': len(pos)}


def csv_dice(run):
    """{(epoch, model): validation mean Dice} for focused segmentation evaluations."""
    rows = {}
    with (run / 'export_csvFile.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['Task-Test'].startswith('Segmentation') and r['DICE'] not in ('', '-'):
                rows[(int(r['Epoch']), r['Model'])] = (float(r['DICE']), r['Task-Train'].startswith('Segmentation'))
    return rows


def pick_epochs(run, rows):
    picks = {}
    for model in ('Student', 'Teacher'):
        focused = [(d, -e) for (e, m), (d, f) in rows.items() if m == model and f]
        if not focused:
            raise RuntimeError('No focused segmentation rows in ' + str(run))
        d, e = max(focused)
        picks.setdefault(-e, []).append('best-' + model.lower())
    last = re.search(r'ckpt_E(\d+)_TH\d+\.pth', (run / 'last_checkpoint.txt').read_text()).group(1)
    picks.setdefault(int(last), []).append('last')
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', default=None, help='comma-separated epochs instead of best/last')
    ap.add_argument('--splits', default='valid,test')
    opt = ap.parse_args()
    import torch
    import os
    opt.runs = [run.resolve() for run in opt.runs]
    opt.out = opt.out.resolve()
    os.chdir(REPO)
    opt.out.mkdir(parents=True, exist_ok=True)
    model, args, head = build_model(opt.out / 'build')
    splits = opt.splits.split(',')
    data = {s: loader(s, args.imgsize) for s in splits}
    results = []
    for run in opt.runs:
        rows = csv_dice(run)
        picks = ({int(e): ['requested'] for e in opt.epochs.split(',')} if opt.epochs else pick_epochs(run, rows))
        for epoch, why in sorted(picks.items()):
            found = sorted(run.glob('ckpt_E%d_TH*.pth' % epoch))
            if len(found) != 1:
                raise RuntimeError('Expected one checkpoint for epoch %d in %s, found %s' % (epoch, run, found))
            ckpt = torch.load(found[0], map_location='cpu')
            for model_name, key in (('Student', 'model'), ('Teacher', 'teacher_model')):
                model.load_state_dict({k.replace('module.', ''): v for k, v in ckpt[key].items()}, strict=True)
                model.eval()
                for s in splits:
                    m = evaluate(model, head, data[s])
                    rec = {'run': run.name, 'epoch': epoch, 'selected_as': '+'.join(why), 'model': model_name,
                           'split': s, 'checkpoint': found[0].name, **m}
                    if s == 'valid' and (epoch, model_name) in rows:
                        rec['csv_mean_dice'] = rows[(epoch, model_name)][0]
                        if abs(rec['csv_mean_dice'] - m['mean_dice']) > 0.05:
                            raise RuntimeError('Validation mean Dice does not reproduce the CSV: %r' % rec)
                    results.append(rec)
                    print(json.dumps(rec), flush=True)
            del ckpt
            torch.cuda.empty_cache()
    (opt.out / 'results.json').write_text(json.dumps(results, indent=2))
    keys = ['run', 'epoch', 'selected_as', 'model', 'split', 'pooled_dice', 'mean_dice', 'pos_mean_dice',
            'neg_empty_rate', 'images', 'positive_images', 'csv_mean_dice', 'checkpoint']
    with (opt.out / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader(); w.writerows(results)
    print('\n%-45s %5s %-28s %-7s %-5s %8s %8s %8s %8s' % ('run', 'epoch', 'selected_as', 'model', 'split',
          'pooled', 'mean', 'pos', 'negEmpty'))
    for r in results:
        print('%-45s %5d %-28s %-7s %-5s %8.2f %8.2f %8.2f %8.2f' % (r['run'], r['epoch'], r['selected_as'],
              r['model'], r['split'], r['pooled_dice'], r['mean_dice'], r['pos_mean_dice'], r['neg_empty_rate']))
    print('SEG_DICE_EVAL_COMPLETE', opt.out, flush=True)


if __name__ == '__main__':
    main()
