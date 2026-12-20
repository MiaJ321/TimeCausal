# TimeCausal: Causal Reasoning for Interpretable Time Series Event Prediction

This repository provides a reference implementation of the paper: *TimeCausal: Causal Reasoning for Interpretable Time Series Event Prediction*

## Framework Overview

![TimeCausal framework](Framework/TimeCausal.png)

Accurately predicting critical events in complex systems such as climate change and financial fluctuations is crucial for decision-making. However, traditional methods for time series often rely excessively on statistical correlations between data points while neglecting underlying causal mechanisms and lacking the necessary decision-making interpretability. To address this challenge, we introduce TimeCausal, an innovative framework for time series analysis that fuses knowledge and data. By leveraging causal reasoning alongside interpretable prototype networks, TimeCausal achieves more accurate predictions while maintaining causal fidelity. First, we infer causal graphs from time-series variables using a latent structural causal model and use the learned structure as an interpretable prior for integrating causal knowledge with heterogeneous temporal and textual data. The core prediction layer employs a causal-aware prototypical adaptive network, using the causal importance matrix to guide the pooling of learnable prototypes in the latent space to transition from pure data-driven to causal logic-guided reasoning. Additionally, TimeCausal constructs an architecture based on the triple alignment of semantic, causal shapelets, and Retrieval Augmented Memory (RAM). It significantly enhances model robustness in complex, few-shot scenarios. Furthermore, TimeCausal employs a predictive LLM that collaborates with the causal-aware prototypical adaptive network to enhance forecasting performance. Experimental results on real-world datasets demonstrate that TimeCausal not only outperforms existing state-of-the-art methods in prediction accuracy but also provides deeper decision support through generated causal explanations, fully highlighting the critical value of causal intelligence in time series forecasting

## Dataset

The datasets are available from TimeCAP.

## Main experiments

Run these commands from the repository root. Each task selects its causal graph, target, input variable order, and RAM embeddings automatically. Use `--causal_path` or `--embedding_path` to supply alternatives. Use `--bert_path` for a local `bert-base-cased` checkpoint.

```bash
python -m timecausal.run --data weather --dataset weather_ny --model timecausal --dnn_type Hybrid --batch_size 32 --prompt_weight 0.4 --knn_weight 0.1 --enc_in 5 --d_model 128 --n_heads 8 --dropout 0.1 --lambda_val 0.5 --causal_top_k 3

python -m timecausal.run --data weather --dataset weather_hs --model timecausal --dnn_type Hybrid --batch_size 32 --prompt_weight 0.4 --knn_weight 0.2 --enc_in 5 --d_model 128 --n_heads 8 --dropout 0.1 --lambda_val 0.0 --causal_top_k 3

python -m timecausal.run --data finance --dataset finance_nikkei --model timecausal --dnn_type Hybrid --batch_size 32 --prompt_weight 0.4 --knn_weight 0.1 --enc_in 9 --d_model 64 --n_heads 4 --dropout 0.0 --lambda_val 0.0 --causal_top_k 3

python -m timecausal.run --data healthcare --dataset healthcare_positive --model timecausal --dnn_type Hybrid --batch_size 16 --prompt_weight 0.1 --knn_weight 0.5 --enc_in 6 --d_model 64 --n_heads 8 --dropout 0.3 --lambda_val 0.6 --causal_top_k 2

python -m timecausal.run --data healthcare --dataset healthcare_mortality --model timecausal --dnn_type Hybrid --batch_size 32 --prompt_weight 0.3 --knn_weight 0.2 --enc_in 4 --d_model 64 --n_heads 8 --dropout 0.2 --lambda_val 0.9 --causal_top_k 2
```

Each prototype reads the history of its assigned input variable. The causal graph supplies a variable-level prior for pooling these prototypes, and `--causal_top_k` sets how many direct target-incoming edges contribute to that prior.

## Learn a causal graph

To learn a new graph, run the graph generator and pass the resulting text file to `--causal_path` in the matching prediction command.

```bash
python -m cause.causal_generator --dataset finance_nikkei --data_root ./dataset --sparsity 15 --epochs 300 --output ./finance_nikkei_graph.txt
```
