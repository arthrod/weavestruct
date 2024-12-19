import os
import random
import json
import mlflow
import mlflow.pytorch
from datasets import load_dataset
from transformers import AutoTokenizer
import torch

from gliner import GLiNERConfig, GLiNER
from gliner.training import Trainer, TrainingArguments
from gliner.data_processing.collator import DataCollatorWithPadding, DataCollator
from gliner.data_processing import WordsSplitter, GLiNERDataset
from gliner.utils import load_config_as_namespace

if __name__ == '__main__':
    # Configuration de MLflow
    mlflow.set_experiment("GLiNER_FineTuning")
    with mlflow.start_run():
        # Initialisation des arguments
        device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        config = {"model_name": "microsoft/deberta-v3-base",
                  "lr_encoder": 5e-5,
                  "weight_decay_encoder": 0.01,
                  "scheduler_type": "linear",
                  "warmup_ratio": 0.1,
                  "train_batch_size": 8,
                  "num_steps": 5000,
                  "save_total_limit": 2}

        # Chargement du Dataset
        dataset = load_dataset("conll2003")
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        words_splitter = WordsSplitter("whitespace")

        train_data = [{"text": " ".join(example['tokens']), "entities": example['ner_tags']}
                     for example in dataset['train']]
        test_data = [{"text": " ".join(example['tokens']), "entities": example['ner_tags']}
                     for example in dataset['validation']]

        # Dataset GLiNER
        model_config = GLiNERConfig(model_name=config["model_name"])
        model = GLiNER(model_config, tokenizer=tokenizer, words_splitter=words_splitter)

        train_dataset = GLiNERDataset(train_data, model_config, tokenizer, words_splitter)
        test_dataset = GLiNERDataset(test_data, model_config, tokenizer, words_splitter)
        data_collator = DataCollatorWithPadding(model_config)

        # Configuration de l'entraînement
        training_args = TrainingArguments(
            output_dir="output/",
            learning_rate=config["lr_encoder"],
            weight_decay=config["weight_decay_encoder"],
            lr_scheduler_type=config["scheduler_type"],
            warmup_ratio=config["warmup_ratio"],
            per_device_train_batch_size=config["train_batch_size"],
            per_device_eval_batch_size=config["train_batch_size"],
            max_steps=config["num_steps"],
            save_total_limit=config["save_total_limit"],
            evaluation_strategy="steps",
            logging_steps=100,
            report_to="none",
            bf16=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )

        # Démarrage de l'entraînement avec logging MLflow
        mlflow.log_params(config)  # Log hyperparamètres
        trainer.train()

        # Évaluation et log des métriques
        metrics = trainer.evaluate()
        print(metrics)
        mlflow.log_metrics(metrics)

        # Sauvegarde du modèle et tokenizer
        model.save_pretrained("output/gliner_finetuned")
        tokenizer.save_pretrained("output/gliner_finetuned")
        mlflow.pytorch.log_model(model, "gliner_model")
