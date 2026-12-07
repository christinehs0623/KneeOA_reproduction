"""Epoch-based HCGN training with the shared Joint-KneeOA comparison protocol."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from cv_protocol import digest, load_protocol
from split_data import image_subset, knee_id


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def build_model(args):
    import HCGN
    if not args.model_name.startswith('HCGN_') or not hasattr(HCGN, args.model_name):
        raise ValueError(f'Unknown HCGN architecture: {args.model_name}')
    return getattr(HCGN, args.model_name)(args=args)


def compute_metrics(labels, predictions):
    kappa = float(cohen_kappa_score(labels, predictions, weights='quadratic'))
    return dict(acc=float(accuracy_score(labels, predictions)),
                f1=float(f1_score(labels, predictions, average='weighted', zero_division=0)),
                kappa=kappa if math.isfinite(kappa) else None,
                mse=float(np.mean((np.asarray(labels) - np.asarray(predictions)) ** 2)))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    labels, predictions, loss_sum = [], [], 0.
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss; training/evaluation aborted')
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.detach()) * len(targets)
            labels.extend(targets.detach().cpu().tolist())
            predictions.extend(outputs.detach().argmax(1).cpu().tolist())
    if not labels:
        raise ValueError('Empty epoch; no validation checkpoint can be selected')
    return loss_sum / len(labels), labels, predictions


def checkpoint_context(protocol, fold, config, normalization):
    return dict(version=1, protocol_sha256=digest(protocol), fold=fold['fold'],
                train_ids_sha256=digest(fold['train']), val_ids_sha256=digest(fold['val']),
                test_ids_sha256=digest(protocol['test_ids']),
                config=config, normalization=normalization)


def keep_validation_bests(directory, model, validation, epoch, best, context):
    """Strict improvement, separate files per metric; the test set is never consulted."""
    selected = []
    for metric in ('acc', 'f1', 'kappa'):
        value = validation.get(metric)
        if value is not None and math.isfinite(value) and value > best.get(metric, -math.inf):
            save_checkpoint(Path(directory) / f'best_{metric}.pth',
                            dict(context=context, model=model.state_dict(), epoch=epoch,
                                 selection_metric=metric, validation=validation))
            best[metric] = value
            selected.append(metric)
    return selected


def normalization_from_training(dataset):
    """Unaugmented, resized pixels from this fold's training knees only."""
    from PIL import Image
    total, squares, count = 0., 0., 0
    transform = transforms.Compose([transforms.Resize((dataset.img_size, dataset.img_size)),
                                    transforms.Grayscale(), transforms.ToTensor()])
    for filename, _ in dataset.samples:
        with Image.open(filename) as image:
            values = transform(image.convert('RGB')).double()
        total += values.sum().item()
        squares += values.square().sum().item()
        count += values.numel()
    if not count:
        raise ValueError('No training pixels for normalization')
    mean = total / count
    std = math.sqrt(max(squares / count - mean * mean, 1e-7))
    return dict(mean=[mean] * 3, std=[std] * 3)


def image_transform(size, normalization, training=False):
    stages = []
    if training:
        from data_augmentation import CorrectBrightness, CorrectContrast, CorrectGamma
        stages += [CorrectBrightness(.7, 1.3), CorrectContrast(.7, 1.3), CorrectGamma(.5, 2.5, res=8)]
    stages += [transforms.Resize((size, size)), transforms.Grayscale(num_output_channels=3),
               transforms.ToTensor(), transforms.Normalize(normalization['mean'], normalization['std'])]
    return transforms.Compose(stages)


def apply_reference_labels(dataset, ids, protocol):
    """Folders locate images; the Joint HDF5 defines comparison ground truth."""
    expected = dict(protocol['ordered_eligible'])
    if [knee_id(path) for path, _ in dataset.samples] != list(ids):
        raise ValueError('Dataset IDs/order differ from the shared fold')
    corrections = []
    for path, label in dataset.samples:
        if label != expected[knee_id(path)]:
            corrections.append(dict(id=knee_id(path), folder_label=label, reference_label=expected[knee_id(path)]))
    dataset.samples = [(path, expected[knee_id(path)]) for path, _ in dataset.samples]
    dataset.imgs = dataset.samples
    dataset.targets = [label for _, label in dataset.samples]
    return corrections


def fit_fold(model, train_loader, val_loader, directory, context, config, device, resume=False):
    """Fit one fold; deliberately has no test loader argument."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(train_loader.dataset.targets, minlength=5)
    weights = 1. / (counts + 1e-6)
    weights = weights / weights.sum() * 5
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=.5)
    best, start = {}, 1
    last = directory / 'last.pth'
    if resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state['context'] != context:
            raise ValueError('Resume checkpoint belongs to a different fold, configuration or protocol')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        best, start = state['best'], state['epoch'] + 1
        torch.set_rng_state(state['torch_rng'].cpu())
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    for epoch in range(start, config['epochs'] + 1):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, labels, predictions = run_epoch(model, val_loader, criterion, device)
        validation = compute_metrics(labels, predictions)
        scheduler.step(val_loss)
        improved = keep_validation_bests(directory, model, validation, epoch, best, context)
        record = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                      validation=validation, improved=improved, lr=optimizer.param_groups[0]['lr'])
        with (directory / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
        save_checkpoint(last, dict(context=context, model=model.state_dict(), epoch=epoch,
                                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), best=best,
                                   torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                                   numpy_rng=np.random.get_state(),
                                   cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []))
        print(f"Fold {context['fold']+1}/5 epoch {epoch}/{config['epochs']}: "
              f"val={validation}, saved={improved}", flush=True)
    write_json(directory / 'training_complete.json',
               dict(epochs=config['epochs'], context_sha256=digest(context), best=best))
    return best


def train(args):
    protocol = load_protocol()
    if args.n_folds != 5 or args.num_classes != 5 or args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError('The comparison requires five folds, five KL classes and positive epochs/batch size')
    config = vars(args).copy()
    resume = config.pop('resume')
    destination = Path(args.log_directory) / args.log_name
    if destination.exists() and not resume:
        raise FileExistsError(f'Use a fresh --log_name or explicitly --resume: {destination}')
    device = torch.device(args.device)
    sources = [Path(args.data_path) / name for name in ('train', 'val', 'test')]
    # Check all IDs and labels before starting an expensive training run.
    corrections = {}
    for fold in protocol['folds']:
        for name in ('train', 'val'):
            dataset = image_subset(sources, fold[name], None, name)
            corrections.update({row['id']: row for row in apply_reference_labels(dataset, fold[name], protocol)})
    test_index = image_subset(sources, protocol['test_ids'], None, 'test')
    corrections.update({row['id']: row for row in apply_reference_labels(test_index, protocol['test_ids'], protocol)})
    destination.mkdir(parents=True, exist_ok=True)
    run = dict(config=config, protocol_sha256=digest(protocol))
    if resume:
        if json.loads((destination / 'run.json').read_text()) != run:
            raise ValueError('Run configuration or fold manifest changed; cannot resume')
    else:
        write_json(destination / 'run.json', run)
        write_json(destination / 'cv_folds.json', protocol)
    write_json(destination / 'label_corrections.json', [corrections[k] for k in sorted(corrections)])
    for fold in protocol['folds']:
        seed = args.seed
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        folder = destination / f"fold_{fold['fold']}"
        folder.mkdir(exist_ok=True)
        train_data = image_subset(sources, fold['train'], None, 'train')
        apply_reference_labels(train_data, fold['train'], protocol)
        train_data.img_size = args.img_size
        normalization_path = folder / 'normalization.json'
        if resume and normalization_path.exists():
            normalization = json.loads(normalization_path.read_text())
        else:
            normalization = normalization_from_training(train_data)
            write_json(normalization_path, normalization)
        train_data.transform = image_transform(args.img_size, normalization, True)
        val_data = image_subset(sources, fold['val'], image_transform(args.img_size, normalization), 'val')
        apply_reference_labels(val_data, fold['val'], protocol)
        context = checkpoint_context(protocol, fold, config, normalization)
        write_json(folder / 'split.json', dict(fold=fold['fold'], train=fold['train'], val=fold['val'],
                                             test=protocol['test_ids'], protocol_sha256=digest(protocol)))
        train_loader = DataLoader(train_data, args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_loader = DataLoader(val_data, args.batch_size, shuffle=False, num_workers=args.num_workers)
        model = build_model(args).to(device)
        fit_fold(model, train_loader, val_loader, folder / 'model', context, config, device, resume)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def train_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_path', default='/data/net/datasets/OAI_Extracted/images/xray/V00_sorted')
    parser.add_argument('--log_directory', default='Output')
    parser.add_argument('--log_name', default='HCGN_joint_protocol')
    parser.add_argument('--model_name', default='HCGN_CONVNEXT_TINY')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=5)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--k', type=int, default=1)
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument('--epsilon', type=float, default=.2)
    parser.add_argument('--use_stochastic', action='store_true')
    parser.add_argument('--resume', action='store_true')
    return parser


def evaluate(args, model_builder=build_model):
    protocol = load_protocol()
    destination = Path(args.log_directory) / args.log_name
    run = json.loads((destination / 'run.json').read_text())
    if run['protocol_sha256'] != digest(protocol):
        raise ValueError('This run used different folds or a different test set')
    if json.loads((destination / 'cv_folds.json').read_text()) != protocol:
        raise ValueError('Saved run fold assignments differ from the common protocol')
    config = run['config']
    sources = [Path(config['data_path']) / name for name in ('train', 'val', 'test')]
    device = torch.device(args.device)
    checkpoints = []
    # Fail before evaluation if any fold is missing, incomplete or from another run.
    for fold in protocol['folds']:
        folder = destination / f"fold_{fold['fold']}"
        normalization = json.loads((folder / 'normalization.json').read_text())
        expected = checkpoint_context(protocol, fold, config, normalization)
        completed = json.loads((folder / 'model/training_complete.json').read_text())
        if completed['epochs'] != config['epochs'] or completed['context_sha256'] != digest(expected):
            raise ValueError(f"Fold {fold['fold']+1} is incomplete or has changed provenance")
        path = folder / 'model' / f'best_{args.selection_metric}.pth'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['context'] != expected or checkpoint['selection_metric'] != args.selection_metric:
            raise ValueError(f'Checkpoint selection/provenance mismatch: {path}')
        checkpoints.append((path, checkpoint))
    output = destination / 'evaluation' / args.selection_metric
    output.mkdir(parents=True, exist_ok=True)
    results, rows, matrices = [], [], []
    for path, checkpoint in checkpoints:
        context = checkpoint['context']
        transform = image_transform(config['img_size'], context['normalization'])
        dataset = image_subset(sources, protocol['test_ids'], transform, 'test')
        apply_reference_labels(dataset, protocol['test_ids'], protocol)
        loader = DataLoader(dataset, config['batch_size'], shuffle=False, num_workers=args.num_workers)
        model_args = dict(config, pretrained=False)  # weights come exclusively from the saved checkpoint
        model = model_builder(SimpleNamespace(**model_args)).to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        _, labels, predictions = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), device)
        metrics = compute_metrics(labels, predictions)
        matrices.append(confusion_matrix(labels, predictions, labels=list(range(5))))
        results.append(dict(fold=context['fold'], checkpoint=str(path),
                            selected_epoch=checkpoint['epoch'], validation=checkpoint['validation'],
                            test=metrics, test_knees=len(labels)))
        rows.extend(dict(fold=context['fold'], id=knee, label=label, prediction=prediction)
                    for knee, label, prediction in zip(protocol['test_ids'], labels, predictions))
        print(f"Fold {context['fold']+1}/5, validation-best {args.selection_metric}, "
              f"epoch {checkpoint['epoch']}, test: {metrics}", flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    aggregate = {}
    for metric in ('acc', 'f1', 'kappa', 'mse'):
        values = [row['test'][metric] for row in results if row['test'][metric] is not None]
        aggregate[metric] = dict(mean=float(np.mean(values)) if values else None,
                                 std=float(np.std(values)) if values else None, valid_folds=len(values))
    summary = dict(protocol_sha256=digest(protocol), selection_metric=args.selection_metric,
                   folds=results, aggregate=aggregate, test_knees=len(protocol['test_ids']))
    write_json(output / 'summary.json', summary)
    with (output / 'predictions.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['fold', 'id', 'label', 'prediction'])
        writer.writeheader(); writer.writerows(rows)
    np.save(output / 'confusion_matrices.npy', np.asarray(matrices))
    text = [f'Five patient-grouped folds; {len(protocol["test_ids"])} fixed test knees.',
            f'Checkpoint selection: validation {args.selection_metric}; test results never select checkpoints.']
    text.extend(f'{metric}: {value["mean"]} +/- {value["std"]}' for metric, value in aggregate.items())
    (output / 'summary.txt').write_text('\n'.join(text) + '\n')
    print(output / 'summary.json', flush=True)
    return summary


def evaluation_parser():
    parser = argparse.ArgumentParser(description='Evaluate all five saved validation-best HCGN checkpoints')
    parser.add_argument('--log_directory', default='Output')
    parser.add_argument('--log_name', default='HCGN_joint_protocol')
    parser.add_argument('--selection_metric', choices=['acc', 'f1', 'kappa'], default='kappa')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=0)
    return parser
