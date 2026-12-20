import torch
import torch.nn as nn
import torch.nn.functional as F  # Added
from torch.utils.data import DataLoader
from torch import optim # Added

import os
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Transformers imports
from transformers import BertConfig, BertModel, BertTokenizer

from timecausal.models.Shapelet import ShapeBottleneckModel, DistThresholdSBM
from timecausal.models.TimeCausal import TimeCausal,PatchTST

from timecausal.utils.tools import EarlyStopping, convert_to_hms, gini_coefficient
from timecausal.utils.shapelet_util import ClassificationResult
from timecausal.data_provider.data_factory import data_provider


class MLP(nn.Module):
    def __init__(self, layer_sizes, dropout_rate=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_rate)
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        return x

def compute_beta(epoch, max_epoch, schedule='cosine'):
    if schedule == 'cosine':
        beta = 1/2 * (1 + np.cos(np.pi*epoch/max_epoch))
    elif schedule == 'linear':
        beta = 1 - epoch/max_epoch
    else:
        beta = 1
    return beta


def compute_shapelet_score(shapelet_distances, cls_weights, y_pred, y_true):
    score = shapelet_distances @ nn.functional.relu(cls_weights.T) / shapelet_distances.shape[-1]
    score_correct = score[y_pred == y_true]
    class_correct = y_true[y_pred == y_true]
    score_class = score_correct.gather(-1, class_correct.unsqueeze(1))
    return score_class.mean().item()


def get_dnn_model(configs):
    dnn_dict = {
        'PatchTST': PatchTST
    }
    return dnn_dict[configs.dnn_type](configs)


class Experiment(object):
    model_dict = {
        'TimeCausal': TimeCausal,
        'SBM': ShapeBottleneckModel,
        'LTS': DistThresholdSBM,
        'DNN': get_dnn_model
    }
    def __init__(self, args):
        device = getattr(args, 'device', 'auto')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('--device cuda requires a CUDA-enabled PyTorch installation and an available GPU')
        self.device = torch.device(device)
        if args.multi_gpu and self.device.type != 'cuda':
            raise ValueError('--multi_gpu requires CUDA')
        self.use_amp = args.amp and self.device.type == 'cuda' and torch.cuda.is_bf16_supported()

        self.train_data, self.train_loader = data_provider(args, flag="TRAIN")
        self.val_data, self.val_loader = data_provider(args, flag='VAL')
        self.test_data, self.test_loader = data_provider(args, flag="TEST")

        args.seq_len = max(self.train_data.max_seq_len, self.test_data.max_seq_len)
        args.pred_len = 0
        
        if hasattr(self.train_data, 'num_feature'):
            args.enc_in = self.train_data.num_feature
        else:
            args.enc_in = self.train_data.feature_df.shape[1]
        args.num_class = len(self.train_data.class_names)
        self.epoch_stop = 0

        # Build Model
        self.args = args
        print(self.device)

        self.loss_fn = nn.CrossEntropyLoss()

        self.knn_k = 5
        self.knn_weight = getattr(args, 'knn_weight', 0.2)

        # -----------------------------------------------------------------------------
        embed_file_path = getattr(args, 'embedding_path', None)
        if embed_file_path is None:
            embed_file_path = Path(__file__).resolve().parents[1] / f'{args.dataset}.pkl'
        if os.path.exists(embed_file_path):
            print(f"Loading external embeddings from {embed_file_path}...")
            with open(embed_file_path, 'rb') as f:
                self.external_embs = pickle.load(f)

            if isinstance(self.external_embs, dict):
                max_idx = max(self.external_embs.keys())
                emb_dim = len(self.external_embs[list(self.external_embs.keys())[0]])

                temp_embs = torch.zeros(max_idx + 1, emb_dim)
                for k, v in self.external_embs.items():
                    temp_embs[k] = torch.tensor(v)
                self.all_embs_tensor = temp_embs.float().to(self.device)
            else:
                self.all_embs_tensor = torch.tensor(self.external_embs).float().to(self.device)

            self.all_embs_tensor = F.normalize(self.all_embs_tensor, p=2, dim=1)
            print(f"Embeddings loaded. Shape: {self.all_embs_tensor.shape}")
        else:
            print(f"[Error] Embedding file not found: {embed_file_path}")
            self.all_embs_tensor = None

        self.bank_emb = None 
        self.bank_label = None

        self.model = self._build_model().to(self.device)
            
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.lr)


        self.prompt_weight = getattr(args, 'prompt_weight', 0.4)
        self.d_llm = getattr(args, 'llm_dim', 768)

        print(f"Loading LLM: {getattr(args, 'llm_model', 'BERT')}")
        if getattr(args, 'llm_model', 'BERT') == 'BERT':

            bert_path = getattr(args, 'bert_path', None)
            if bert_path is None:
                local_bert_path = Path('bert-base-cased').resolve()
                bert_path = str(local_bert_path) if local_bert_path.is_dir() else 'bert-base-cased'
                
            self.llm_config = BertConfig.from_pretrained(bert_path)
            self.llm_config.num_hidden_layers = getattr(args, 'llm_layers', 6)
            self.llm_config.output_attentions = True
            self.llm_config.output_hidden_states = True
            
            self.llm_model = BertModel.from_pretrained(bert_path, config=self.llm_config).to(self.device)
            self.tokenizer = BertTokenizer.from_pretrained(bert_path)
        else:
            pass

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            self.tokenizer.pad_token = '[PAD]'

        for param in self.llm_model.parameters():
            param.requires_grad = False

        mlp_sizes = [self.d_llm, int(self.d_llm / 4), args.num_class]
        self.mlp_proj = MLP(mlp_sizes, dropout_rate=0.1).to(self.device)
        self.proj_optimizer = torch.optim.Adam(self.mlp_proj.parameters(), lr=1e-3)
        # ---------------------------

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=self.args.train_epochs)
        
        self.checkpoint_dir = "./checkpoints/{}/{}/variable_prototypes/dnn-{}_seed-{}_k-{}_div-{}_reg-{}_eps-{}_beta-{}_dfunc-{}_cls-{}".format(
            self.args.model,
            self.args.dataset,
            self.args.dnn_type,
            self.args.seed,
            self.args.num_shapelet,
            self.args.lambda_div,
            self.args.lambda_reg,
            self.args.epsilon,
            self.args.beta_schedule,
            self.args.distance_func,
            self.args.sbm_cls
        )
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self._save_semantic_mapping('initial')

    def _save_semantic_mapping(self, stage):
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if not isinstance(model, TimeCausal):
            return
        metadata = model.deep_model.prompt_encoder.mapping_metadata()
        metadata['model_parameter_count'] = sum(p.numel() for p in model.parameters())
        metadata['args'] = vars(self.args)
        path = Path(self.checkpoint_dir) / f'semantic_mapping_{stage}.json'
        with path.open('w', encoding='utf-8') as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)

    def _set_epoch(self, epoch):
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if isinstance(model, TimeCausal):
            model.deep_model.set_epoch(epoch)

    def load_checkpoint(self):
        path = Path(self.checkpoint_dir) / 'checkpoint.pth'
        checkpoint = torch.load(path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if 'mlp_proj_state_dict' in checkpoint:
                self.mlp_proj.load_state_dict(checkpoint['mlp_proj_state_dict'])
            self._set_epoch(checkpoint.get('epoch', self.args.train_epochs - 1))
        else:
            self.model.load_state_dict(checkpoint)
            self._set_epoch(self.args.train_epochs - 1)

    def print_args(self):
        for arg in vars(self.args):
            print(f"{arg}: {getattr(self.args, arg)}")

    def _build_model(self):
        shapelet_lengths = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
        num_shapelet = [self.args.num_shapelet] * len(shapelet_lengths)
        
        if self.args.model == 'TimeCausal':
            model = self.model_dict[self.args.model](
                configs=self.args,
                num_shapelet=num_shapelet,
                shapelet_len=shapelet_lengths,
                device=self.device,
            )
        else:
            model = self.model_dict[self.args.model](
                configs=self.args,
                num_shapelet=num_shapelet,
                shapelet_len=shapelet_lengths,
            )

        if self.args.multi_gpu:
            model = nn.DataParallel(model)
        return model
    
    def _compute_criterion(self, logits, label):
        loss_type = getattr(self.args, 'loss_type', 'balance')
        if loss_type == 'balance':
            loss_cls_list = []
            for c in range(self.args.num_class):
                idx_c = label == c
                if torch.sum(idx_c) > 0:
                    _loss = nn.functional.cross_entropy(logits[idx_c], label[idx_c], reduction='mean')
                    loss_cls_list.append(_loss)
            return sum(loss_cls_list) / len(loss_cls_list) if len(loss_cls_list) > 0 else nn.functional.cross_entropy(logits, label)
        else:
            return nn.functional.cross_entropy(logits, label)

    def _init_knn_bank(self):
        if self.all_embs_tensor is None:
            return

        print("Initializing k-NN Bank from Training Indices...")
        train_indices_list = []
        train_labels_list = []

        for i, (batch_x, label, padding_mask, index,batch_y_llm) in enumerate(self.train_loader):
            train_indices_list.append(index.to(self.device))
            train_labels_list.append(label.long().squeeze(-1).to(self.device))

        all_train_indices = torch.cat(train_indices_list, dim=0) # [N_train]
        self.bank_label = torch.cat(train_labels_list, dim=0)    # [N_train]

        # [N_train, Dim]
        self.bank_emb = self.all_embs_tensor[all_train_indices] 
        
        print(f"k-NN Bank Ready. Bank Size: {self.bank_emb.shape[0]}")

    def _get_knn_logits_from_index(self, batch_indices):
        if self.bank_emb is None:
            return torch.zeros(len(batch_indices), self.args.num_class).to(self.device)

        batch_size = len(batch_indices)
        query_emb = self.all_embs_tensor[batch_indices]
        sim_matrix = torch.matmul(query_emb, self.bank_emb.t())
        topk_sim, topk_indices = torch.topk(sim_matrix, k=self.knn_k, dim=1)

        knn_labels = self.bank_label[topk_indices]

        weights = torch.tensor([2.0] + [1.0] * (self.knn_k - 1)).to(self.device)
        weights = weights.unsqueeze(0).expand(batch_size, -1) # [Batch, K]

        knn_logits = torch.zeros(batch_size, self.args.num_class).to(self.device)
        knn_logits.scatter_add_(1, knn_labels, weights)
        
        return knn_logits
        
    def train(self):
        torch.set_float32_matmul_precision('medium')
        checkpoint_dir = self.checkpoint_dir

        time_start = time.time()

        if self.bank_emb is None:
            self._init_knn_bank()

        def save_multi_model(path):
            state_dict = {
                'model_state_dict': self.model.state_dict(),
                'mlp_proj_state_dict': self.mlp_proj.state_dict(),
                'epoch': epoch,
            }
            torch.save(state_dict, path + '/' + 'checkpoint.pth')

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True, delta=0, save_func=save_multi_model)
        train_step = 0

        for epoch in range(self.args.train_epochs):
            self._set_epoch(epoch)
                
            self.model.train()
            self.mlp_proj.train()

            train_loss = []

            for i, (batch_x, label, padding_mask, index,batch_y_llm) in enumerate(self.train_loader):
                index = index.to(self.device)

                train_step += 1
                batch_x = batch_x.float().to(self.device)
                label = label.long().squeeze(-1).to(self.device)
                padding_mask = padding_mask.float().to(self.device)

                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    if self.args.model == 'DNN':
                        logits_ts = self.model(batch_x, padding_mask, None, None)
                        ts_loss_term = 0
                    else:
                        logits_ts, model_info = self.model(batch_x, padding_mask, None, None)
                        ts_loss_term = model_info.loss.mean()

                    batch_text = self.train_data.get_text(index)
                    prompt = [f"Classify the following time series based on description: {t}" for t in batch_text]
                    encoded_inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
                    
                    # LLM (No Grad)
                    llm_outputs = self.llm_model(**encoded_inputs)
                    prompt_emb = llm_outputs.last_hidden_state
                    
                    # Pooling & Projection
                    mask = encoded_inputs.attention_mask.unsqueeze(-1).expand(prompt_emb.size()).float()
                    pooled_emb = torch.sum(prompt_emb * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                    logits_text = self.mlp_proj(pooled_emb)

                    logits_knn = self._get_knn_logits_from_index(index)

                    w_p = self.prompt_weight
                    w_k = self.knn_weight
                    w_ts = 1.0 - w_p - w_k

                    logits = w_ts * logits_ts + w_p * logits_text + w_k * logits_knn

                    loss_cls = self._compute_criterion(logits, label)

                    loss = loss_cls + ts_loss_term
                    
                    if self.args.model in ['TimeCausal']:
                        beta = compute_beta(epoch, self.args.train_epochs, self.args.beta_schedule)
                        shapelet_loss = self._compute_criterion(model_info.shapelet_preds, label)
                        loss += beta * shapelet_loss

                if self.args.gradient_accumulation_steps > 1:
                    loss = loss / self.args.gradient_accumulation_steps
                
                loss.backward()

                if train_step % self.args.gradient_accumulation_steps == 0:
                    if self.args.gradient_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.args.gradient_clip)

                    self.optimizer.step()
                    self.proj_optimizer.step()
                    
                    if self.args.pos_weight:
                        self.model.step()
                    
                    self.optimizer.zero_grad()
                    self.proj_optimizer.zero_grad()
                
                train_loss.append(loss.item())

            train_loss = np.mean(train_loss)

            vali_loss, val_accuracy, val_f1_macro = self.validation()
            
            time_now = time.time()
            time_remain = (time_now - time_start) * (self.args.train_epochs - epoch) / (epoch + 1)

            if (epoch + 1) % self.args.log_interval == 0:
                print(f"Epoch {epoch}/{self.args.train_epochs} | Train Loss {train_loss:.4f} | Val Accuracy {val_accuracy:.4f} | Val F1-Macro {val_f1_macro:.4f} | Time Remain {convert_to_hms(time_remain)}")
            if self.args.lr_decay:
                self.scheduler.step()

            if epoch >= self.args.min_epochs:
                early_stopping(vali_loss, self.model, checkpoint_dir)
            
            if early_stopping.early_stop:
                print("Early stopping")
                self.epoch_stop = epoch
                break
            else:
                self.epoch_stop = epoch
            sys.stdout.flush()

        self.load_checkpoint()
        
        return self.model

    def validation(self):
        if self.bank_emb is None:
            self._init_knn_bank()
        
        preds = []
        trues = []
        self.model.eval()
        self.mlp_proj.eval()
        
        with torch.no_grad():
            for i, (batch_x, label, padding_mask, index,batch_y_llm) in enumerate(self.val_loader):
                index = index.to(self.device)

                batch_x = batch_x.float().to(self.device)
                label = label.long().squeeze(-1).to(self.device)
                padding_mask = padding_mask.float().to(self.device)

                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    if self.args.model == 'DNN':
                        logits_ts = self.model(batch_x, padding_mask, None, None)
                    else:
                        logits_ts, _ = self.model(batch_x, padding_mask, None, None)

                    batch_text = self.val_data.get_text(index)
                    prompt = [f"Classify the following time series based on description: {t}" for t in batch_text]
                    encoded_inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
                    llm_outputs = self.llm_model(**encoded_inputs)
                    prompt_emb = llm_outputs.last_hidden_state
                    mask = encoded_inputs.attention_mask.unsqueeze(-1).expand(prompt_emb.size()).float()
                    pooled_emb = torch.sum(prompt_emb * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                    logits_text = self.mlp_proj(pooled_emb)

                    logits_knn = self._get_knn_logits_from_index(index)

                    w_p = self.prompt_weight
                    w_k = self.knn_weight
                    w_ts = 1.0 - w_p - w_k
                    
                    logits = w_ts * logits_ts + w_p * logits_text + w_k * logits_knn

                preds.append(logits.cpu())
                trues.append(label.cpu())

        preds = torch.cat(preds, dim=0)
        trues = torch.cat(trues, dim=0)
        probs = torch.nn.functional.softmax(preds, dim=1)
        predictions = torch.argmax(probs, dim=1).cpu().numpy()
        trues_np = trues.flatten().cpu().numpy()

        accuracy = accuracy_score(trues_np, predictions)
        f1_macro = f1_score(trues_np, predictions, average='macro')

        vali_loss = -f1_macro

        self.model.train()
        self.mlp_proj.train()
        return vali_loss, accuracy, f1_macro


    def test(self, save_csv=True, result_dir=None):
        self._save_semantic_mapping('evaluation')
        if not os.path.isdir(result_dir):
            try:
                os.makedirs(result_dir)
            except:
                pass

        if self.bank_emb is None:
            self._init_knn_bank()
        
        @dataclass
        class Buffer:
            x_data: list = field(default_factory=list)
            trues: list = field(default_factory=list)
            preds: list = field(default_factory=list) # Fused logits
            shapelet_preds: list = field(default_factory=list)
            dnn_preds: list = field(default_factory=list)
            p: list = field(default_factory=list)
            d: list = field(default_factory=list)
            eta: list = field(default_factory=list)
            loss: list = field(default_factory=list)

        buffer = Buffer()
        self.model.eval()
        self.mlp_proj.eval()
        
        with torch.no_grad():
            for i, (batch_x, label, padding_mask, index,batch_y_llm) in enumerate(self.test_loader):
                batch_x = batch_x.float().to(self.device)
                label = label.long().squeeze(-1).to(self.device)
                padding_mask = padding_mask.float().to(self.device)

                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    index = index.to(self.device)

                    model_info = None
                    if self.args.model == 'DNN':
                        logits_ts = self.model(batch_x, padding_mask, None, None)
                        ts_loss = 0
                    else:
                        logits_ts, model_info = self.model(batch_x, padding_mask, None, None, gating_value=self.args.gating_value)
                        ts_loss = model_info.loss.mean()

                    batch_text = self.test_data.get_text(index)
                    prompt = [f"Classify the following time series based on description: {t}" for t in batch_text]
                    encoded_inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
                    llm_outputs = self.llm_model(**encoded_inputs)
                    prompt_emb = llm_outputs.last_hidden_state
                    mask = encoded_inputs.attention_mask.unsqueeze(-1).expand(prompt_emb.size()).float()
                    pooled_emb = torch.sum(prompt_emb * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                    logits_text = self.mlp_proj(pooled_emb)

                    logits_knn = self._get_knn_logits_from_index(index)

                    w_p = self.prompt_weight
                    w_k = self.knn_weight
                    w_ts = 1.0 - w_p - w_k
                    
                    logits = w_ts * logits_ts + w_p * logits_text + w_k * logits_knn

                    y_llm_onehot = F.one_hot(batch_y_llm.long(), num_classes=self.args.num_class).float().to(self.device)
                    lambda_val = self.args.lambda_val
                    logits = lambda_val * y_llm_onehot + (1 - lambda_val) * logits

                    loss = nn.functional.cross_entropy(logits, label, reduction='none') + ts_loss
                
                buffer.loss.append(loss.flatten())
                buffer.x_data.append(batch_x.cpu())
                buffer.trues.append(label.cpu())
                buffer.preds.append(logits.cpu())
                
                if self.args.model != 'DNN' and model_info is not None:
                    buffer.p.append(model_info.p.cpu())
                    buffer.d.append(model_info.d.cpu())
                    buffer.shapelet_preds.append(model_info.shapelet_preds.cpu())
                    if self.args.model == 'TimeCausal':
                        buffer.eta.append(model_info.eta.cpu())
                        buffer.dnn_preds.append(model_info.dnn_preds.cpu())
                        
        probs = torch.nn.functional.softmax(torch.cat(buffer.preds, dim=0), dim=1)
        predictions = torch.argmax(probs, dim=1)
        trues = torch.cat(buffer.trues, dim=0).flatten()

        predictions_np = predictions.cpu().numpy()
        trues_np = trues.cpu().numpy()
        probs_np = probs.cpu().numpy()
        
        accuracy = accuracy_score(trues_np, predictions_np)
        f1_macro = f1_score(trues_np, predictions_np, average='macro')
        
        try:
            if probs_np.shape[1] == 2:
                auroc_macro = roc_auc_score(trues_np, probs_np[:, 1])
            else:
                auroc_macro = roc_auc_score(trues_np, probs_np, multi_class='ovr', average='macro')
        except Exception as e:
            print(f"Warning: Could not compute AUROC: {e}")
            auroc_macro = 0.0

        cls_result = ClassificationResult(
            x_data=torch.cat(buffer.x_data, dim=0).cpu(),
            trues=trues.cpu(),
            preds=predictions.cpu(),
            loss=torch.cat(buffer.loss, dim=0).mean().item(),
            accuracy=accuracy
        )
        cls_result.f1_macro = f1_macro
        cls_result.auroc_macro = auroc_macro

        
        if self.args.model != 'DNN':
            cls_result.p = torch.cat(buffer.p, dim=0).cpu()
            cls_result.d = torch.cat(buffer.d, dim=0).cpu()
            cls_result.shapelet_preds = torch.cat(buffer.shapelet_preds, dim=0).cpu()
            if self.args.model == 'TimeCausal':
                cls_result.eta = torch.cat(buffer.eta, dim=0).cpu()
                cls_result.w = self.model.sbm.output_layer.weight.detach().cpu()
                cls_result.shapelets = self.model.sbm.get_shapelets()
            else:
                cls_result.w = self.model.output_layer.weight.detach().cpu()
                cls_result.shapelets = self.model.get_shapelets()

        if save_csv:
            summary_dict = dict()
            for arg in vars(self.args):
                if arg in [
                    'model', 'dataset', 'dnn_type', 
                    'train_epochs', 'num_shapelet', 'lambda_reg', 'lambda_div', 'epsilon', 'lr', 
                    'seed', 'pos_weight', 'beta_schedule', 'gating_value',
                    'distance_func', 'sbm_cls', 'prompt_weight', 'llm_model' # Added prompt related args
                ]:
                    summary_dict[arg] = [getattr(self.args, arg)]

            summary_dict['test_accuracy'] = accuracy
            summary_dict['test_f1_macro'] = f1_macro
            summary_dict['test_auroc_macro'] = auroc_macro
            summary_dict['epoch_stop'] = self.epoch_stop
            if self.args.model != 'DNN':
                summary_dict['eta_mean'] = cls_result.eta.mean().cpu().item() if self.args.model == 'TimeCausal' else None
                summary_dict['eta_std'] = cls_result.eta.std().cpu().item() if self.args.model == 'TimeCausal' else None
                summary_dict['shapelet_score'] = compute_shapelet_score(cls_result.d, cls_result.w, cls_result.preds, cls_result.trues)

            summary_df = pd.DataFrame(summary_dict)
            current_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            summary_df.to_csv(f"{result_dir}/{self.args.dataset}-{self.args.seed}-{self.args.model}-{self.args.num_shapelet}-{current_time}.csv", index=False)
            print(f"Test summary saved.")
        
        return cls_result
