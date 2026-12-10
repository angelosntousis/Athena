"""Supervised pooling/LSTM training, checkpoint loading and cross-validation.

Run ``python run.py train encoders --help`` from the repository root.
The neural study preserves the sparse baselines' seed-3 fold IDs and verifies
published prediction arrays before training. Loss, optimization and checkpoint
selection retain the historical experimental behavior.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from .data import cross_validation_split, load_train_split
from .embeddings import ImdbTokenizer, PretrainedEmbeddings
from .encoders import EmbedAndPoolEncoder, LSTMEncoder, SoftmaxRegressor

from src import ROOT
TRAINING_DEFAULTS = dict(classifier_dropout=0.1, learning_rate=0.001, batch_size=64)
LSTM_DEFAULTS = dict(hidden_size=20, num_layers=1, lstm_dropout=0.0)

def random_embedding_table(shape, padding_idx):
    """Replace pretrained values while preserving the vocabulary and vector size."""
    table = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
    table *= 1 / np.sqrt(shape[1])
    table[padding_idx] = 0
    return table

def half_training_indices(fit_indices, labels):
    """Select half the fitting reviews with the original sentiment proportions."""
    subset, _ = train_test_split(
        fit_indices, train_size=0.5, stratify=labels[fit_indices], random_state=0
    )
    return subset

class LabelledCorpus(Dataset):
    def __init__(self, X, y):
        """Receives a list of variable-length token-id sequences and labels."""
        self.X = [torch.tensor(x, dtype=torch.long) for x in X]
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def collate_labelled_texts(batched_pairs, padding_value=0):
    X_rows, y_rows = zip(*batched_pairs)
    X_batch = pad_sequence(X_rows, batch_first=True, padding_value=padding_value)
    y_batch = torch.stack(y_rows)
    return X_batch, y_batch

def training_one_epoch(model, dataloader, optimizer, criterion, device="cpu"):
    if isinstance(device, str):
        device = torch.device(device)

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logprobs = model(X_batch)
        loss = criterion(logprobs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y_batch.size(0)
        predictions = logprobs.argmax(dim=1)
        total_correct += (predictions == y_batch).sum().item()
        total_examples += y_batch.size(0)

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }

def evaluate(model, dataloader, criterion, device="cpu"):
    if isinstance(device, str):
        device = torch.device(device)

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    preds_list = []
    labels_list = []
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logprobs = model(X_batch)
            loss = criterion(logprobs, y_batch)

            total_loss += loss.item() * y_batch.size(0)
            predictions = logprobs.argmax(dim=1)
            total_correct += (predictions == y_batch).sum().item()
            total_examples += y_batch.size(0)
            preds_list.append(predictions.tolist())
            labels_list.append(y_batch.tolist())

    return {
        "predictions": preds_list,
        "labels": labels_list,
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }

def train(
    training_set,
    validation_set,
    tokenizer: ImdbTokenizer,
    emb_model: PretrainedEmbeddings,
    num_classes: int,
    enc_type: str,
    save_to="temp",
    enc_kwargs={'freeze_embeddings': True},
    regressor_kwargs={'hidden_size1': 50, 'hidden_size2': 50, 'dropout': 0.},
    opt_kwargs={'learning_rate': 1e-3, 'weight_decay': 1e-4, 'batch_size': 64, 'num_epochs': 20},
    device='cpu'
):
    """Receives a training set and a validation set and returns a trained neural network model"""

    # Copy settings so padding/class metadata does not mutate caller dictionaries.
    enc_kwargs = dict(enc_kwargs)
    regressor_kwargs = dict(regressor_kwargs)
    opt_kwargs = dict(opt_kwargs)

    time_start = time.time()

    print("Tokenizing texts...")
    # Convert the training and validation sets to vectors
    training_vectors = [tokenizer.ids(text) for text, label in training_set]
    training_labels = [int(label) for text, label in training_set]
    validation_vectors = [tokenizer.ids(text) for text, label in validation_set]
    validation_labels = [int(label) for text, label in validation_set]

    time_tokenizing = time.time()
    print(f"Tokenization done! Time taken: {time_tokenizing - time_start:.3f} seconds")

    pad_id = emb_model.vocab.index(emb_model.pad_token)

    train_dataset = LabelledCorpus(training_vectors, training_labels)
    val_dataset = LabelledCorpus(validation_vectors, validation_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=opt_kwargs['batch_size'],
        shuffle=True,
        collate_fn=lambda batch: collate_labelled_texts(batch, padding_value=pad_id),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=opt_kwargs['batch_size'],
        shuffle=False,
        collate_fn=lambda batch: collate_labelled_texts(batch, padding_value=pad_id),
    )

    time_dataloader = time.time()
    print(f"Dataloader done! Time taken: {time_dataloader - time_tokenizing:.3f} seconds")

    if isinstance(device, str):
        device = torch.device(device)

    # save architecture-defining arguments
    enc_kwargs['padding_idx'] = pad_id
    regressor_kwargs['num_classes'] = num_classes
    args = {
        'enc_kwargs': enc_kwargs,
        'regressor_kwargs': regressor_kwargs,
        'enc_type': enc_type,
    }
    with open(f"{save_to}.json", "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2, ensure_ascii=False)

    if enc_type == 'embed-and-pool':
        encoder = EmbedAndPoolEncoder(
            embedding_matrix=torch.tensor(emb_model.vectors, dtype=torch.float32),
            **enc_kwargs
         )
    elif enc_type == 'lstm':
         encoder = LSTMEncoder(
             embedding_matrix=torch.tensor(emb_model.vectors, dtype=torch.float32),
             **enc_kwargs
         )
    else:
        raise ValueError(f"I do not know this encoder type: {enc_type}")

    model = SoftmaxRegressor(
        encoder=encoder,
        **regressor_kwargs
    ).to(device)

    criterion = nn.NLLLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt_kwargs['learning_rate'], weight_decay=opt_kwargs['weight_decay'])

    metrics = []
    for epoch in tqdm(range(opt_kwargs['num_epochs'])):
        train_metrics = training_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        metrics.append({"train_metrics": train_metrics, "val_metrics": val_metrics})

        print(
            f"Epoch {epoch + 1:02d} | "
            f"train loss: {train_metrics['loss']:.4f} | "
            f"train acc: {train_metrics['accuracy']:.4f} | "
            f"val loss: {val_metrics['loss']:.4f} | "
            f"val acc: {val_metrics['accuracy']:.4f}"
            )

        # Saving the best model according to validation loss
        if epoch != 0:
            if val_metrics["loss"] <= best_val_loss:
                best_val_loss = val_metrics["loss"]
                torch.save(model.state_dict(), f"{save_to}.pt")
                best_epoch = epoch
        else:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), f"{save_to}.pt")
            best_epoch = epoch

    time_training = time.time()
    print(f"Training done! Time taken: {time_training - time_dataloader:.3f} seconds")

    return metrics, best_epoch

def load(path, emb_model: PretrainedEmbeddings, device="cpu"):
    """
    Reconstruct the model architecture (using {path}.json) and load trained weights (using {path}.pt) and return it.
    """

    with open(f"{path}.json", "r", encoding="utf-8") as f:
        args = json.load(f)

    with open(f"{path}.pt", "rb") as f:
        state_dict = torch.load(f, map_location=device, weights_only=True)

    if isinstance(device, str):
        device = torch.device(device)

    if args['enc_type'] == 'embed-and-pool':
        encoder = EmbedAndPoolEncoder(
            embedding_matrix=torch.tensor(emb_model.vectors, dtype=torch.float32),
            **args['enc_kwargs']
         )
    elif args['enc_type'] == 'lstm':
         encoder = LSTMEncoder(
             embedding_matrix=torch.tensor(emb_model.vectors, dtype=torch.float32),
             **args['enc_kwargs']
         )
    else:
        raise ValueError(f"I do not know this encoder type: {args['enc_type']}")

    model = SoftmaxRegressor(
        encoder=encoder,
        **args['regressor_kwargs']
    )

    model.load_state_dict(state_dict)
    model = model.to(device)
    return model

def predict_logprobs(
    model: SoftmaxRegressor,
    tokenizer: ImdbTokenizer,
    texts,
    batch_size: int,
    device='cpu'
):
    """Receives a training set and a validation set and returns a trained neural network model"""

    vectors = [tokenizer.ids(text) for text in texts]
    labels = [0 for _ in texts]

    pad_id = model.encoder.pad_idx

    dl = DataLoader(
        LabelledCorpus(vectors, labels),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_labelled_texts(batch, padding_value=pad_id),
    )

    if isinstance(device, str):
        device = torch.device(device)


    model.eval()

    preds_list = []
    labels_list = []
    logprobs_list = []
    with torch.no_grad():
        for x_batch, y_batch in dl:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logprobs = model(x_batch)
            logprobs_list.extend(logprobs.cpu().numpy())

    return np.array(logprobs_list)

class Fold(NamedTuple):
    fit: np.ndarray
    validation: np.ndarray
    evaluation: np.ndarray

def prepare_folds(n_reviews, split_seed=3):
    """Return sparse baseline row indices for fitting, choosing an epoch and scoring."""
    folds = {}
    for fold, training, evaluation in cross_validation_split(n_reviews, 5, split_seed):
        # sparse baseline resets the inner seed to 0 for each fold.
        shuffled = np.random.default_rng(0).permutation(training)
        n_validation = round(0.1 * len(training))
        folds[fold] = Fold(shuffled[n_validation:], shuffled[:n_validation], evaluation)
    return folds

def check_baselines(labels, folds, split_seed):
    """Match each saved prediction to its original row, fold and sentiment label."""
    expected_fold = np.full(len(labels), -1)
    all_rows = np.arange(len(labels))
    for number, fold in folds.items():
        np.testing.assert_array_equal(np.sort(np.concatenate(fold)), all_rows)
        expected_fold[fold.evaluation] = number
    if (expected_fold < 0).any() or sum(len(f.evaluation) for f in folds.values()) != len(labels):
        raise ValueError("Every review must appear in exactly one evaluation fold.")

    folder = ROOT / "results" / "baselines"
    with (folder / "index.csv").open() as index:
        files = [row["file"] for row in csv.DictReader(index) if int(row["split_seed"]) == split_seed]
    if not files:
        raise ValueError(f"No saved sparse baseline predictions for seed {split_seed}.")
    for filename in files:
        with np.load(folder / filename) as saved:
            ids = saved["row_id"]
            np.testing.assert_array_equal(np.sort(ids), all_rows, err_msg=filename)
            np.testing.assert_array_equal(saved["split_seed"], np.full_like(ids, split_seed), err_msg=filename)
            np.testing.assert_array_equal(saved["fold"], expected_fold[ids], err_msg=filename)
            np.testing.assert_array_equal(saved["label"], labels[ids], err_msg=filename)
    return len(files)

def train_fold(texts, labels, fold, *, encoder, embeddings, tokenizer,
               freeze_embeddings=True, epochs=20, device="cpu", history_path=None, settings=None,
               seed=0):
    """Fit one neural encoder and return outer-fold scores and review predictions.

    The seed sets initial weights, batch order and dropout. Folds stay fixed.
    """
    if encoder not in ("embed-and-pool", "lstm") or epochs < 1:
        raise ValueError("Choose embed-and-pool or lstm and at least one epoch.")
    torch.manual_seed(seed)
    if settings is None:
        settings = {**TRAINING_DEFAULTS, **LSTM_DEFAULTS}
    enc_kwargs = {"freeze_embeddings": freeze_embeddings}
    if encoder == "lstm":
        enc_kwargs.update(hidden_size=settings["hidden_size"], num_layers=settings["num_layers"],
                          lstm_dropout=settings.get("lstm_dropout", 0.0))

    with TemporaryDirectory() as tmp:
        checkpoint = str(Path(tmp) / "model")
        start = perf_counter()
        history, best_epoch = train(
            [(texts[i], labels[i]) for i in fold.fit],
            [(texts[i], labels[i]) for i in fold.validation],
            tokenizer, embeddings, num_classes=2, enc_type=encoder, device=device,
            enc_kwargs=enc_kwargs, save_to=checkpoint,
            regressor_kwargs={"hidden_size1": 50, "hidden_size2": 50,
                              "dropout": settings["classifier_dropout"]},
            opt_kwargs={"learning_rate": settings["learning_rate"], "weight_decay": 1e-4,
                        "batch_size": settings["batch_size"], "num_epochs": epochs},
        )
        train_seconds = perf_counter() - start
        if history_path is not None:
            with history_path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy"])
                for epoch, metrics in enumerate(history, start=1):
                    epoch_train, epoch_val = metrics["train_metrics"], metrics["val_metrics"]
                    writer.writerow([epoch, epoch_train["loss"], epoch_train["accuracy"], epoch_val["loss"], epoch_val["accuracy"]])
        model = load(checkpoint, embeddings, device=device)
        log_probs = predict_logprobs(
            model, tokenizer, [texts[i] for i in fold.evaluation], batch_size=64, device=device,
        )

    gold = labels[fold.evaluation]
    predicted = log_probs.argmax(axis=1)
    scores = {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(gold, predicted, average="macro"),
        "best_epoch": best_epoch + 1,
        "train_seconds": train_seconds,
    }
    predictions = {"row_id": fold.evaluation, "label": gold, "prediction": predicted,
                   "prob_positive": np.exp(log_probs[:, 1])}
    return scores, predictions

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    train = commands.add_parser(
        "train", help="Train and log one five-fold IMDb configuration.",
        argument_default=argparse.SUPPRESS,
    )
    train.add_argument("--config", type=Path, help="YAML settings; explicit command-line options take precedence.")
    train.add_argument("--encoder", choices=("embed-and-pool", "lstm"))
    train.add_argument("--embedding", choices=("glove", "fasttext", "word2vec"))
    train.add_argument("--device", choices=("cuda", "cpu"), help="Default: cuda.")
    train.add_argument("--weights", choices=("frozen", "fine-tuned", "random-trainable"), help="Default: frozen.")
    train.add_argument("--half-data", action=argparse.BooleanOptionalAction,
                       help="Fit on a stratified half of each fitting set (default: false).")
    train.add_argument("--seed", type=int,
                       help="Training seed for weights, batch order and dropout; folds stay fixed (default: 0).")
    for key in ("hidden_size", "num_layers", "batch_size", "epochs"):
        train.add_argument("--" + key.replace("_", "-"), dest=key, type=int)
    for key in ("lstm_dropout", "classifier_dropout", "learning_rate"):
        train.add_argument("--" + key.replace("_", "-"), dest=key, type=float)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    explicit = vars(args).copy()
    explicit.pop("command")
    config_path = explicit.pop("config", None)
    saved = {}
    if config_path is not None:
        import yaml
        try:
            with config_path.open() as file:
                saved = yaml.safe_load(file)
        except (OSError, yaml.YAMLError) as exc:
            parser.error(f"Cannot load {config_path}: {exc}")
        if not isinstance(saved, dict):
            parser.error("The encoder config must be a mapping of setting names to values.")
    hyperparameters = {*TRAINING_DEFAULTS, *LSTM_DEFAULTS, "epochs"}
    accepted = hyperparameters | {"encoder", "embedding", "device", "weights", "half_data", "seed"}
    unknown = set(saved) - accepted
    if unknown:
        parser.error(f"Unknown encoder settings: {', '.join(map(str, sorted(unknown, key=str)))}")
    options = dict(device="cuda", weights="frozen", half_data=False, seed=0, epochs=20,
                   **TRAINING_DEFAULTS)
    options.update(saved)
    options.update(explicit)
    choices = {
        "encoder": ("embed-and-pool", "lstm"),
        "embedding": ("glove", "fasttext", "word2vec"),
        "device": ("cuda", "cpu"),
        "weights": ("frozen", "fine-tuned", "random-trainable"),
    }
    for key, allowed in choices.items():
        if options.get(key) not in allowed:
            parser.error(f"Set {key} to one of {allowed} using --{key} or --config.")
    if options["encoder"] == "lstm":
        options = {**LSTM_DEFAULTS, **options}
    for key in ("hidden_size", "num_layers", "batch_size", "epochs"):
        if key in options and (type(options[key]) is not int or options[key] <= 0):
            parser.error(f"{key} must be a positive integer.")
    if type(options["seed"]) is not int or options["seed"] < 0:
        parser.error("seed must be a nonnegative integer.")
    if type(options["half_data"]) is not bool:
        parser.error("half_data must be true or false.")
    for key in ("lstm_dropout", "classifier_dropout"):
        if key in options and (type(options[key]) not in (int, float) or not 0 <= options[key] < 1):
            parser.error(f"{key} must be a number in [0, 1).")
    if type(options["learning_rate"]) not in (int, float) or not np.isfinite(options["learning_rate"]) or options["learning_rate"] <= 0:
        parser.error("learning_rate must be a positive finite number.")
    if options["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the GPU allocation and the PyTorch installation.")

    split_seed = 3
    texts, labels = load_train_split()
    folds = prepare_folds(len(texts), split_seed)
    checked = check_baselines(labels, folds, split_seed)
    if options["half_data"]:
        for number, fold in folds.items():
            folds[number] = fold._replace(fit=half_training_indices(fold.fit, labels))
    print("fold   fit    validation   evaluation")
    for number, fold in folds.items():
        print(f"{number:>4} {len(fold.fit):>6} {len(fold.validation):>13} {len(fold.evaluation):>12}")
    print(f"Verified {len(texts):,} IMDb reviews against {checked} sparse baselines (seed {split_seed}).")
    settings = {key: options[key] for key in hyperparameters if key in options}
    run_training(texts, labels, folds, split_seed, options["encoder"], options["embedding"], options["device"],
                 weights=options["weights"], half_data=options["half_data"], seed=options["seed"], settings=settings)

def run_training(texts, labels, folds, split_seed, encoder, embedding, device, *, weights="frozen",
                 half_data=False, seed=0, settings=None):
    import wandb

    root = ROOT
    vectors = PretrainedEmbeddings(str(root / ".local" / "embeddings" / f"imdb_{embedding}.txt.gz"), 300)
    if weights == "random-trainable":
        vectors.vectors = random_embedding_table(vectors.vectors.shape, vectors.vocab.index(vectors.pad_token))
    tokenizer = ImdbTokenizer(vectors, embedding)
    config = dict(encoder=encoder, embedding=embedding, split_seed=split_seed, seed=seed, folds=len(folds),
                  weights=weights, freeze_embeddings=(weights == "frozen"), fit_fraction=0.5 if half_data else 1.0,
                  epochs=20, device=device, dataset="stanfordnlp/imdb", **TRAINING_DEFAULTS)
    if encoder == "lstm":
        config.update(LSTM_DEFAULTS)
    config.update(settings or {})
    name = f"{encoder}-{embedding}"
    if weights != "frozen":
        name += f"-{weights}"
    if half_data:
        name += "-half-data"
    if seed != 0:
        # Seed 0 keeps the names of the published runs.
        name += f"-seed-{seed}"
    run_name = None if os.environ.get("WANDB_SWEEP_ID") else name
    log_dir = root / ".local" / "runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with wandb.init(entity=os.environ.get("WANDB_ENTITY"),
                    project=os.environ.get("WANDB_PROJECT", "athena-imdb"),
                    mode=os.environ.get("WANDB_MODE", "offline"), dir=str(log_dir),
                    name=run_name, config=config) as run:
        output = root / ".local" / "runs" / "encoders" / f"{name}-{run.id}"
        output.mkdir(parents=True, exist_ok=True)
        all_predictions = np.empty_like(labels)
        for number, fold in folds.items():
            print(f"{name} | fold {number + 1}/{len(folds)}", flush=True)
            scores, predictions = train_fold(texts, labels, fold, encoder=encoder, embeddings=vectors,
                                             tokenizer=tokenizer, device=device, epochs=run.config["epochs"],
                                             freeze_embeddings=config["freeze_embeddings"],
                                             settings=run.config, seed=seed,
                                             history_path=output / f"epochs-fold-{number}.csv")
            np.savez_compressed(output / f"fold-{number}.npz", **predictions)
            all_predictions[fold.evaluation] = predictions["prediction"]
            run.log({"fold": number, "fold/fit_reviews": len(fold.fit),
                     **{f"fold/{key}": value for key, value in scores.items()}})
        run.summary["accuracy"] = accuracy_score(labels, all_predictions)
        run.summary["macro_f1"] = f1_score(labels, all_predictions, average="macro")

if __name__ == "__main__":
    main()
