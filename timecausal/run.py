import argparse
import copy
from pathlib import Path
import random
import numpy as np


DATASETS = {
    'weather_ny': ('weather', 'weather_causal_probability_relationships_ny.txt', 'Rain',
                   'Humidity,Air Pressure,Temperature,Wind Speed,Wind Direction'),
    'weather_hs': ('weather', 'weather_causal_probability_relationships_hs.txt', 'Rain',
                   'Humidity,Air Pressure,Temperature,Wind Speed,Wind Direction'),
    'finance_nikkei': ('finance', 'finance_causal_probability_relationships.txt', 'Nikkei_',
                       'SP500,VIX,Nikkei_225,FTSE_100,Gold_Futures,Crude_Oil_Futures,EUR_USD,USD_JPY,USD_CNY'),
    'healthcare_positive': ('healthcare', 'healthcare_causal_probability_relationships_positive.txt', 'Label',
                            'total_specimens,total_a,total_b,pos_rate,a_rate,b_rate'),
    'healthcare_mortality': ('healthcare', 'healthcare_causal_probability_relationships_mortality.txt', 'Label',
                             'Influenza_Deaths,Pneumonia_Deaths,All_Deaths,P_I_Death_Percent'),
}


def get_args():
    parser = argparse.ArgumentParser()

    # TimeCausal model hyperparameters
    parser.add_argument("--data", choices=['weather', 'finance', 'healthcare'])
    parser.add_argument("--data_root", default="./dataset", help="Directory containing weather, finance and healthcare data")

    parser.add_argument("--causal_path", type=Path)
    parser.add_argument("--causal_top_k", type=int, help="Number of target-incoming edges used by the graph prior")
    parser.add_argument("--semantic_feature_names", help="Comma-separated variables in input channel order")
    parser.add_argument("--semantic_prior_strength", type=float, default=0.5)
    parser.add_argument("--embedding_path", type=Path, help="RAM embedding file (defaults to the dataset's bundled file)")
    parser.add_argument("--bert_path", help="Local BERT directory or Hugging Face model ID")
    parser.add_argument("--num_prototypes", type=int, default=16, help="原型的数量")
    parser.add_argument("--num_class", type=int, default=2, help="类别数量")
    parser.add_argument("--dnn_type_base", type=str, default='PatchTST', 
                        choices=['PatchTST'])

    parser.add_argument("--model", type=str.lower, default='timecausal', choices=['timecausal'])

    parser.add_argument("--target_variable", type=str, choices=['Nikkei_', 'Rain', 'Label'])

    parser.add_argument("--dnn_type", type=str, default='Hybrid', choices=['Hybrid'])
    parser.add_argument("--dataset", type=str, default="weather_ny")
    parser.add_argument("--lambda_reg", type=float, default=0.1)
    parser.add_argument("--lambda_div", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=1)
    parser.add_argument("--num_shapelet", type=int, default=10)

    parser.add_argument("--gating_value", type=float, default=1)
    parser.add_argument("--pos_weight", action="store_true")
    parser.add_argument("--sbm_cls", type=str, default='linear')
    parser.add_argument("--distance_func", type=str, default='euclidean')
    parser.add_argument("--beta_schedule", type=str, default='constant')
    parser.add_argument("--memory_efficient", action="store_true")

    # Text processing config
    parser.add_argument("--use_text", action="store_true", help="Enable text processing for classification")
    parser.add_argument("--lm_model", type=str, default='BERT', 
                        choices=['BERT'],
                        help="Language model for text encoding (default: BERT)")

    # Experiment config
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--lr_decay", action="store_true")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_clip", type=float, default=0)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--loss_type", type=str, default='balance', choices=['naive', 'balance'],
                        help="Loss type: 'naive' for standard cross-entropy, 'balance' for balanced per-class loss")
    parser.add_argument('--log_interval', type=int, default=20)
    parser.add_argument("--min_epochs", type=int, default=0)
    parser.add_argument("--train_epochs", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--multi_gpu", action='store_true')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument("--test_only", action='store_true')
    parser.add_argument("--seed", type=int, default=8237)
    parser.add_argument("--amp", action='store_false', default=True)

    # basic config
    parser.add_argument('--task_name', default='classification', choices=['classification'])
    parser.add_argument('--model_id', type=str, default='test', help='model id')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    
    # Additional text processing parameters
    parser.add_argument("--llm_dim", type=int, default=768, help="LLM embedding dimension (768 for BERT-base)")
    parser.add_argument("--llm_layers", type=int, default=6, help="Number of LLM layers to use/load") 
    #0.4 0.1 weather ny
    #0.4 0.2 weather hs
    #finance 0.4 0.1
    #healthcare 0.3 0.2 0.1 0.5
    parser.add_argument("--prompt_weight", type=float, default=0.4, help="Weight for text logits in fusion (0.0 to 1.0)")
    parser.add_argument("--knn_weight", type=float, default=0.1, help="Weight for case logits in fusion (0.0 to 1.0)")

    # DNN model configs
    #5
    #1
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    #rain 5
    #finance 10
    #healthcare MT 5 PT 6
    parser.add_argument('--enc_in', type=int, default=5, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    #512
    #64 finance
    #weather 128
    #healthcare 64
    parser.add_argument('--d_model', type=int, default=128, help='dimension of model')
    #weather 8
    #healthcare 8
    #finance 4
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    #2
    #1 timecap
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    #2048
    #128 timecap
    #weather 1024 healthcare 1024
    #finance 1024
    parser.add_argument('--d_ff', type=int, default=1024, help='dimension of ff layers')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    #0.1 weather 
    #finance 0.0
    #healthcare 0.2 positive 0.3
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

    parser.add_argument('--seq_len', type=int, default=24, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--lambda_val', type=float, default=0.5, help='lambda value for LLM fusion')

    args = parser.parse_args()
    if args.dataset == 'healthcare_moritalty':
        args.dataset = 'healthcare_mortality'
    graph_config = DATASETS.get(args.dataset)
    if graph_config is None:
        if not all((args.data, args.causal_path, args.target_variable, args.semantic_feature_names)):
            parser.error('custom datasets require --data, --causal_path, --target_variable and --semantic_feature_names')
    else:
        data, graph_name, target, features = graph_config
        if args.data is not None and args.data != data:
            parser.error(f'{args.dataset} requires --data {data}')
        args.data = data
        args.causal_path = args.causal_path or Path(__file__).with_name(graph_name)
        args.target_variable = args.target_variable or target
        args.semantic_feature_names = args.semantic_feature_names or features
    args.semantic_feature_names = [name.strip() for name in args.semantic_feature_names.split(',')]
    if not all(args.semantic_feature_names):
        parser.error('--semantic_feature_names cannot contain empty names')
    if args.causal_top_k is None:
        args.causal_top_k = 2 if args.data == 'healthcare' else 3
    if args.causal_top_k < 1:
        parser.error('--causal_top_k must be positive')
    if not 0 <= args.semantic_prior_strength < 1:
        parser.error('--semantic_prior_strength must be in [0, 1)')
    args.embedding_path = args.embedding_path or Path(__file__).with_name(f'{args.dataset}.pkl')
    # Use the TimeCausal model registry key regardless of CLI capitalization.
    args.model = 'TimeCausal'
    args.root_path = f"{args.data_root}/{args.dataset}"
    args.is_training = True
    return args


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    args = get_args()
    import torch
    from timecausal.exp.experiment_classification import Experiment
    random_seeds = [8237,2020,42] if args.seed == -1 else [copy.deepcopy(args.seed)]

    all_results = []
    result_files = []

    for i, seed in enumerate(random_seeds):
        set_seed(seed)
        args.seed = seed

        print(f"{'=' * 5} Experiment {i} (Seed: {seed}) {'=' * 5} ", flush=True)
        experiment = Experiment(args=args)
        experiment.print_args()
        print()

        if not args.test_only:
            experiment.train()
            print(f"{'=' * 5} Training Done {'=' * 5} ")
            torch.cuda.empty_cache()
            print()

        if args.test_only:
            experiment.load_checkpoint()
        
        print(f"{'=' * 5} Test {'=' * 5} ")
        test_result = experiment.test(
            save_csv=True,
            result_dir=f"./result/{args.model}"
        )

        import pickle
        with open(f"{experiment.checkpoint_dir}/test_results.pkl", 'wb') as f:
            pickle.dump(test_result, f)
        print(f"Test results saved at: {experiment.checkpoint_dir}/test_results.pkl")

        print(f"Test | Loss {test_result.loss:.4f} | Accuracy {test_result.accuracy:.4f} | F1-Macro {test_result.f1_macro:.4f} | AUROC-Macro {test_result.auroc_macro:.4f}")
        print()

        all_results.append({
            'seed': seed,
            'loss': test_result.loss,
            'accuracy': test_result.accuracy,
            'f1_macro': test_result.f1_macro,
            'auroc_macro': test_result.auroc_macro,
        })

        import glob
        from datetime import datetime
        result_pattern = f"./result/{args.model}/{args.dataset}-{seed}-{args.model}-{args.num_shapelet}-*.csv"
        matching_files = glob.glob(result_pattern)
        if matching_files:
            result_files.append(max(matching_files, key=lambda path: Path(path).stat().st_mtime))
        
        torch.cuda.empty_cache()

    if len(all_results) > 1:
        import pandas as pd
        import numpy as np
        from datetime import datetime
        
        print(f"{'=' * 5} Summary (Average over {len(all_results)} seeds) {'=' * 5}")

        metrics = ['loss', 'accuracy', 'f1_macro', 'auroc_macro']
        summary_dict = {
            'metric': [],
            'mean': [],
            'std': [],
            'min': [],
            'max': []
        }
        
        for metric in metrics:
            values = [r[metric] for r in all_results]
            summary_dict['metric'].append(metric)
            summary_dict['mean'].append(np.mean(values))
            summary_dict['std'].append(np.std(values))
            summary_dict['min'].append(np.min(values))
            summary_dict['max'].append(np.max(values))
            
            print(f"{metric:15s}: {np.mean(values):.4f} ± {np.std(values):.4f} (min: {np.min(values):.4f}, max: {np.max(values):.4f})")

        summary_df = pd.DataFrame(summary_dict)
        current_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        summary_file = f"./result/{args.model}/{args.dataset}-summary-{current_time}.csv"
        summary_df.to_csv(summary_file, index=False)
        print(f"\nSummary saved at: {summary_file}")

        if result_files:
            try:
                all_dfs = []
                for file in result_files:
                    df = pd.read_csv(file)
                    all_dfs.append(df)

                combined_df = pd.concat(all_dfs, ignore_index=True)

                numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
                summary_stats = {}
                for col in numeric_cols:
                    if col != 'seed':
                        summary_stats[f'{col}_mean'] = [combined_df[col].mean()]
                        summary_stats[f'{col}_std'] = [combined_df[col].std()]

                detailed_summary = pd.DataFrame(summary_stats)
                detailed_file = f"./result/{args.model}/{args.dataset}-detailed-summary-{current_time}.csv"
                detailed_summary.to_csv(detailed_file, index=False)
                print(f"Detailed summary saved at: {detailed_file}")
            except Exception as e:
                print(f"Warning: Could not create detailed summary: {e}")
        
        print()

