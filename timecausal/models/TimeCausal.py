import torch
import torch.nn as nn
from timecausal.utils.shapelet_util import ModelInfo
from timecausal.models.Shapelet import ShapeBottleneckModel
from timecausal.models.PatchTST import Model as PatchTST
from timecausal.proto.semantic_prototypes import SemanticPromptEncoder

class HybridPromptModel(nn.Module):

    def __init__(self, configs, device):
        super().__init__()
        self.configs = configs
        self.current_epoch = 0

        self.backbone = dnn_dict.get(configs.dnn_type_base, PatchTST)(configs)

        feature_names = configs.semantic_feature_names
        if len(feature_names) != configs.enc_in:
            raise ValueError(f'Expected {configs.enc_in} input feature names, got {len(feature_names)}')
        self.prompt_encoder = SemanticPromptEncoder(
            feature_names=feature_names,
            target_variable=configs.target_variable,
            causal_file_path=configs.causal_path,
            num_prototypes=configs.num_prototypes,
            prototype_dim=configs.d_model,
            window=configs.seq_len,
            top_k=configs.causal_top_k,
            prior_strength=configs.semantic_prior_strength,
        )

        self.alpha_predictor = nn.Sequential(
            nn.Linear(configs.d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        ).to(device)

        self.causal_head = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_model),
            nn.BatchNorm1d(configs.d_model),
            nn.ReLU(), 
            nn.Dropout(0.1),
            nn.Linear(configs.d_model, configs.num_class)
        ).to(device)
        

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        dec_out = self.backbone(x, x_mark_enc, x_dec, x_mark_dec, mask)
        weighted_proto, _ = self.prompt_encoder(x) # [B, 1, D]

        sample_alpha = self.alpha_predictor(weighted_proto.squeeze(1))
        causal_logits = self.causal_head(weighted_proto.squeeze(1))
        if self.current_epoch < 5: 
            alpha = 0.0
        else:
            alpha = sample_alpha
        final_output = (1 - alpha) * dec_out + alpha * causal_logits
        return final_output

dnn_dict = {
    'PatchTST': PatchTST,
    'Hybrid': HybridPromptModel
}

class TimeCausal(nn.Module):
    def __init__(
            self,
            configs,
            num_shapelet=[5, 5, 5, 5],
            shapelet_len=[0.1, 0.2, 0.3, 0.5],
            device=None,
        ):

        super().__init__()       

        self.configs = configs
        self.sbm = ShapeBottleneckModel(
            configs=configs,
            num_shapelet=num_shapelet,
            shapelet_len=shapelet_len
        )

        if configs.dnn_type == 'Hybrid':
            if device is None:
                device = getattr(configs, 'device', None)
                if device is None:
                    device_str = getattr(configs, 'device_str', 'cuda:2')
                    device = torch.device(device_str)
            self.deep_model = dnn_dict[configs.dnn_type](configs, device=device)
        else:
            self.deep_model = dnn_dict[configs.dnn_type](configs)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, gating_value=None):
        sbm_out, model_info = self.sbm(x)
        deep_out = self.deep_model(x, x_mark_enc, x_dec, x_mark_dec, mask)

        # Gini Index: compute the gating value
        p = nn.functional.softmax(sbm_out, dim=-1)
        c = sbm_out.shape[-1]
        gini = p.pow(2).sum(-1, keepdim=True)
        sbm_util = (c * gini - 1)/(c-1)

        if gating_value is not None:
            mask = (sbm_util > gating_value).float()
            sbm_util = torch.ones_like(sbm_util) * mask + sbm_util * (1 - mask)
        deep_util = torch.ones_like(sbm_util) - sbm_util
        output = sbm_util * sbm_out + deep_util * deep_out

        return output, ModelInfo(d=model_info.d, 
                                 p=model_info.p,
                                 eta=sbm_util,
                                 shapelet_preds=sbm_out,
                                 dnn_preds=deep_out,
                                 preds=output,
                                 loss=self.loss().unsqueeze(0))

    def loss(self):
        return self.sbm.loss()

    def step(self):
        self.sbm.step()
